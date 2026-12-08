/*
 * native/src/cuda/frontend_f2_scouts.cu
 *
 * Phase 2 & 3 Sovereign CUDA Tokenizer-Free Perceptual Front-End, Arbitrary-V Tsallis-1.5,
 * Physical 2-Level CSR F2 Compaction (T -> T_pulsos), and Zero-Sync S1 / S2 / Gate G0 Partition:
 *   - Multi-tile warp-reduced cuda_tsallis15_cap_fwd_bwd for arbitrary V (256 .. 16384+!)
 *   - Single-pass causal UTF-8 ByteShockFrontEnd over recent_bytes[B,64] + batch_bytes[B,T] (0 19x replay!)
 *   - wave_lags = (1, 2, 3, 5, 8, 13), fixed rep3 checking ids[t-3] (fixes E-07!), delimiter-masked morpheme_span
 *   - 2-Level CSR Prefix-Scan Physical Compaction T -> T_pulsos + exact backward scatter to poles
 *   - Deterministic Zero-Sync 3-bucket S1 / S2 / Gate G0 GPU partition + Frontier Scout window scorer
 */

#include "scar_cuda_common.cuh"

/* ============================================================================
 * 1. Arbitrary-V Multi-Tile Warp-Reduced Tsallis-1.5 (Entmax-1.5) Cap + FY Loss/Grad
 *    Removes Triton V <= 4096 cap; exact to < 1e-6 across V in [2 .. 131072+]!
 * ============================================================================ */

__global__ void scar_tsallis15_cap_fwd_bwd_kernel(
    const float* __restrict__ d_scores,     /* [N, V] */
    const int32_t* __restrict__ d_targets,  /* [N] or NULL */
    const uint8_t* __restrict__ d_ooc_mask, /* [N] or NULL */
    float vacuum_kappa,
    float* __restrict__ d_probs_out,        /* [N, V] or NULL */
    uint8_t* __restrict__ d_actions_out,    /* [N] or NULL */
    int32_t* __restrict__ d_actions_i32_out,/* [N] or NULL */
    float* __restrict__ d_grad_scores_out,  /* [N, V] or NULL */
    float* __restrict__ d_loss_accum,       /* [4] {loss_fy_sum, loss_vac_sum, in_cone_cnt, ooc_cnt} or NULL */
    int N,
    int V
) {
    if (V <= 0) return;

    int tid = (int)threadIdx.x; /* 256 threads = 8 warps */
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ float s_fmax[8];
    __shared__ int   s_imax[8];
    __shared__ double sd_sum[8];

    for (size_t n = (size_t)blockIdx.x; n < (size_t)N; n += (size_t)gridDim.x) {
        const float* z_row = d_scores + n * (size_t)V;

        /* Pass 1: Multi-tile warp-reduced zmax & argmax across arbitrary V (no +-1e30 clamp -> exact FLT_MAX!) */
        float local_max = -FLT_MAX;
        int   local_arg = 0;
        for (int i = tid; i < V; i += 256) {
            float z = scar_dev_sanitize(z_row[i]);
            if (z > local_max || (z == local_max && i < local_arg)) {
                local_max = z;
                local_arg = i;
            }
        }
        /* Intra-warp max + argmax */
        for (int m = 16; m >= 1; m >>= 1) {
            float oz = __shfl_xor_sync(SCAR_FULL_WARP_MASK, local_max, m);
            int   oi = __shfl_xor_sync(SCAR_FULL_WARP_MASK, local_arg, m);
            if (oz > local_max || (oz == local_max && oi < local_arg)) {
                local_max = oz;
                local_arg = oi;
            }
        }
        if (lane == 0) {
            s_fmax[warp] = local_max;
            s_imax[warp] = local_arg;
        }
        __syncthreads();

        if (tid == 0) {
            float gmax = s_fmax[0];
            int   garg = s_imax[0];
            for (int w = 1; w < 8; ++w) {
                if (s_fmax[w] > gmax || (s_fmax[w] == gmax && s_imax[w] < garg)) {
                    gmax = s_fmax[w];
                    garg = s_imax[w];
                }
            }
            s_fmax[0] = gmax;
            s_imax[0] = garg;
        }
        __syncthreads();

        double zmax = (double)s_fmax[0];
        int best_idx = s_imax[0];

        /* Pass 2: 34-step float64 bisection solving sum_{i=0}^{V-1} [0.5*(z_i - lambda)]_+^2 == 1
         * Bracket: shifted tau = lambda - zmax in [-2.0, -2.0 / sqrt(V)] */
        double lo = -2.0;
        double hi = -2.0 / sqrt((double)V);
        #pragma unroll 1
        for (int it = 0; it < 34; ++it) {
            double mid = 0.5 * (lo + hi);
            double part = 0.0;
            for (int i = tid; i < V; i += 256) {
                double zi = (double)scar_dev_sanitize(z_row[i]) - zmax;
                double u = 0.5 * (zi - mid);
                if (u > 0.0) part += u * u;
            }
            part = scar_warp_reduce_sum_f64(part);
            if (lane == 0) sd_sum[warp] = part;
            __syncthreads();
            if (tid == 0) {
                double tot = 0.0;
                for (int w = 0; w < 8; ++w) tot += sd_sum[w];
                sd_sum[0] = tot;
            }
            __syncthreads();
            if (sd_sum[0] > 1.0) {
                lo = mid;
            } else {
                hi = mid;
            }
            __syncthreads();
        }

        double tau_star = 0.5 * (lo + hi);

        /* Pass 3: Compute sum_p and sum(u^3) in float64 for exact Fenchel-Young conjugate Omega*(z) */
        double p_sum_loc = 0.0;
        double u3_sum_loc = 0.0;
        for (int i = tid; i < V; i += 256) {
            double zi = (double)scar_dev_sanitize(z_row[i]) - zmax;
            double u = 0.5 * (zi - tau_star);
            if (u > 0.0) {
                double p = u * u;
                p_sum_loc += p;
                u3_sum_loc += u * p;
            }
        }
        p_sum_loc = scar_warp_reduce_sum_f64(p_sum_loc);
        if (lane == 0) sd_sum[warp] = p_sum_loc;
        __syncthreads();
        if (tid == 0) {
            double tot = 0.0;
            for (int w = 0; w < 8; ++w) tot += sd_sum[w];
            sd_sum[0] = (tot > 1e-15) ? tot : 1.0;
        }
        __syncthreads();
        double p_norm_denom = sd_sum[0];
        __syncthreads();

        u3_sum_loc = scar_warp_reduce_sum_f64(u3_sum_loc);
        if (lane == 0) sd_sum[warp] = u3_sum_loc;
        __syncthreads();
        if (tid == 0) {
            double tot3 = 0.0;
            for (int w = 0; w < 8; ++w) tot3 += sd_sum[w];
            sd_sum[1] = tot3;
        }
        __syncthreads();
        double u3_tot = sd_sum[1];

        uint8_t is_ooc = (d_ooc_mask != nullptr) ? d_ooc_mask[n] : 0u;
        int tgt = (d_targets != nullptr) ? d_targets[n] : -1;
        if (is_ooc) tgt = 0; /* 0x00 physical vacuum abstention target! */

        /* Write sparse probabilities and/or exact analytical gradient (p_i - 1_{i == tgt}) */
        float max_p = 0.0f;
        for (int i = tid; i < V; i += 256) {
            double zi = (double)scar_dev_sanitize(z_row[i]) - zmax;
            double u = 0.5 * (zi - tau_star);
            float p_i = (u > 0.0) ? (float)((u * u) / p_norm_denom) : 0.0f;
            if (i == best_idx) max_p = p_i;
            if (d_probs_out) {
                d_probs_out[n * (size_t)V + (size_t)i] = p_i;
            }
            if (d_grad_scores_out) {
                if (tgt >= 0 && tgt < V) {
                    /* Exact Danskin / Fenchel-Young analytical gradient wrt z_i: p_i - delta_{i, tgt} */
                    float g_i = p_i - ((i == tgt) ? 1.0f : 0.0f);
                    d_grad_scores_out[n * (size_t)V + (size_t)i] = g_i;
                } else {
                    d_grad_scores_out[n * (size_t)V + (size_t)i] = 0.0f;
                }
            }
        }

        /* Emit action (full int32_t if requested + collision-safe non-zero uint8_t avoiding best_idx >= 256 wrap to 0x00!) */
        if ((d_actions_out || d_actions_i32_out) && (tid == (best_idx & 255))) {
            /* Abstain to 0x00 when channel 0 wins OR peak score falls below vacuum_kappa */
            bool abstain = (best_idx == 0) || (vacuum_kappa > 0.0f && (float)zmax < vacuum_kappa && max_p < 0.15f);
            if (d_actions_i32_out) {
                d_actions_i32_out[n] = abstain ? 0 : best_idx;
            }
            if (d_actions_out) {
                d_actions_out[n] = abstain ? 0u : scar_vocab_token_to_nonvac_byte((uint32_t)best_idx);
            }
        }

        if (tid == 0 && d_loss_accum && tgt >= 0 && tgt < V) {
            double z_tgt_shifted = (double)scar_dev_sanitize(z_row[tgt]) - zmax;
            /* Omega*(z - zmax) - (z_tgt - zmax) + 4/3 == Omega*(z) - z_tgt + 4/3 (shift-invariant!) */
            double loss_fy = tau_star + (2.0 / 3.0) * u3_tot - z_tgt_shifted + (4.0 / 3.0);
            if (loss_fy < 0.0) loss_fy = 0.0;
            if (loss_fy > 1.0e34) loss_fy = 1.0e34;
            float lf = scar_dev_sanitize((float)loss_fy);
            if (is_ooc) {
                atomicAdd(&d_loss_accum[1], lf);
                atomicAdd(&d_loss_accum[3], 1.0f);
            } else {
                atomicAdd(&d_loss_accum[0], lf);
                atomicAdd(&d_loss_accum[2], 1.0f);
            }
        }
        __syncthreads();
    }
}

int cuda_tsallis15_cap_fwd_bwd(
    const float* d_scores,
    const int32_t* d_targets,
    const uint8_t* d_ooc_mask,
    float vacuum_kappa,
    float* d_probs_out,
    uint8_t* d_actions_out,
    float* d_grad_scores_out,
    float* d_loss_accum,
    int N,
    int V,
    cudaStream_t stream
) {
    if (N <= 0 || V <= 0) return 0;
    uint32_t gx = ((size_t)N > 2147483647ULL) ? 2147483647u : (uint32_t)N;
    scar_tsallis15_cap_fwd_bwd_kernel<<<gx, 256, 0, stream>>>(
        d_scores, d_targets, d_ooc_mask, vacuum_kappa,
        d_probs_out, d_actions_out, nullptr, d_grad_scores_out, d_loss_accum, N, V
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int cuda_tsallis15_cap_fwd_bwd_i32(
    const float* d_scores,
    const int32_t* d_targets,
    const uint8_t* d_ooc_mask,
    float vacuum_kappa,
    float* d_probs_out,
    int32_t* d_actions_i32_out,
    float* d_grad_scores_out,
    float* d_loss_accum,
    int N,
    int V,
    cudaStream_t stream
) {
    if (N <= 0 || V <= 0) return 0;
    uint32_t gx = ((size_t)N > 2147483647ULL) ? 2147483647u : (uint32_t)N;
    scar_tsallis15_cap_fwd_bwd_kernel<<<gx, 256, 0, stream>>>(
        d_scores, d_targets, d_ooc_mask, vacuum_kappa,
        d_probs_out, nullptr, d_actions_i32_out, d_grad_scores_out, d_loss_accum, N, V
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

/* ============================================================================
 * 2. Single-Pass Causal UTF-8 ByteShockFrontEnd + 2-Level CSR Compaction T -> T_pulsos
 * ============================================================================ */

SCAR_DEV bool scar_dev_is_delimiter_byte(uint8_t b) {
    return scar_is_delimiter_byte(b) != 0;
}

SCAR_DEV int scar_dev_rolled64_col(int c, int shift) {
    int sh = shift & 63;
    return (c & ~63) + ((c - sh) & 63);
}

SCAR_DEV int scar_dev_fetch_causal_byte(
    const uint8_t* row_batch,
    const uint8_t* row_recent,
    int r_len,
    int pos
) {
    if (pos >= 0) {
        return (int)row_batch[pos];
    }
    int h_idx = r_len + pos; /* pos < 0; valid if h_idx >= 0 */
    if (h_idx >= 0 && h_idx < r_len && row_recent != nullptr) {
        return (int)row_recent[h_idx];
    }
    return -1;
}

/*
 * Pass 1A: Single-pass causal wave superposition (wave_lags = 0,1,2,3,5,8,13),
 * FIXED rep3 checking ids[t-3] (E-07!), and delimiter-masked morpheme_span (max_span=12).
 * Matches scar_engine_cpu.c 1-to-1! Grid: (T, B), Block: 128 threads. Zero 19x replay!
 */
__global__ void scar_frontend_byte_stem_fwd_kernel(
    const uint8_t* __restrict__ d_batch_bytes,      /* [B, T] */
    const uint8_t* __restrict__ d_recent_bytes,     /* [B, 64] */
    const uint32_t* __restrict__ d_recent_len,      /* [B] */
    const float* __restrict__ d_form_poles,         /* [V, d_form] */
    const float* __restrict__ d_world_poles,        /* [V, d_world] */
    const float* __restrict__ d_head_scalars,       /* [16] */
    float* __restrict__ d_hf_bytes_out,             /* [B * T, d_form] */
    float* __restrict__ d_hw_bytes_out,             /* [B * T, d_world] */
    uint32_t B,
    uint32_t T,
    uint32_t d_form,
    uint32_t d_world,
    uint32_t V
) {
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd_red[4];

    const int k_lags[6] = {1, 2, 3, 5, 8, 13};
    const float k_def_nw[7] = {0.40f, 0.20f, 0.13f, 0.10f, 0.07f, 0.06f, 0.04f};
    float nw[7];
    #pragma unroll
    for (int i = 0; i < 7; ++i) {
        nw[i] = d_head_scalars ? scar_dev_sanitize(d_head_scalars[6 + i]) : k_def_nw[i];
    }

    int v_mod = (int)((V >= 2u) ? V : 256u);
    size_t bt_tot = (size_t)B * (size_t)T;
    #pragma unroll 1
    for (size_t bt_idx = (size_t)blockIdx.x; bt_idx < bt_tot; bt_idx += (size_t)gridDim.x) {
        uint32_t b = (uint32_t)(bt_idx / (size_t)T);
        uint32_t t = (uint32_t)(bt_idx - (size_t)b * (size_t)T);

        const uint8_t* row_b = d_batch_bytes + (size_t)b * (size_t)T;
        const uint8_t* row_r = d_recent_bytes ? (d_recent_bytes + (size_t)b * 64ULL) : nullptr;
        int r_len = d_recent_len ? (int)(d_recent_len[b] <= 64u ? d_recent_len[b] : 64u) : 0;

        int raw_id0 = (int)row_b[t];
        int id_m1 = scar_dev_fetch_causal_byte(row_b, row_r, r_len, (int)t - 1);
        int id_m2 = scar_dev_fetch_causal_byte(row_b, row_r, r_len, (int)t - 2);
        int id_m3 = scar_dev_fetch_causal_byte(row_b, row_r, r_len, (int)t - 3);

        /* Fixed rep3 checking raw causal bytes (E-07 + V4-01 V-modulo safe!) */
        bool rep1 = (id_m1 >= 0) && (raw_id0 == id_m1);
        bool rep2 = rep1 && (id_m2 >= 0) && (id_m1 == id_m2);
        bool rep3 = rep2 && (id_m3 >= 0) && (id_m2 == id_m3);

        int id0 = raw_id0 % v_mod;
        int lag_ids[6];
        #pragma unroll
        for (int l = 0; l < 6; ++l) {
            int raw_lag = scar_dev_fetch_causal_byte(row_b, row_r, r_len, (int)t - k_lags[l]);
            lag_ids[l] = (raw_lag >= 0) ? (raw_lag % v_mod) : -1;
        }

        /* Delimiter-masked morpheme span ids (s = 0..11, stops at s > 0 if raw byte is delimiter) */
        int span_ids[12];
        int span_len = 1;
        span_ids[0] = id0;
        for (int s = 1; s < 12; ++s) {
            int pid = scar_dev_fetch_causal_byte(row_b, row_r, r_len, (int)t - s);
            if (pid < 0 || scar_dev_is_delimiter_byte((uint8_t)pid)) break;
            span_ids[s] = pid % v_mod;
            span_len = s + 1;
        }

        float* hf_dst = d_hf_bytes_out + bt_idx * (size_t)d_form;
        float* hw_dst = d_hw_bytes_out + bt_idx * (size_t)d_world;

        /* 1. Compute hf_acc with 64-block cyclic shifts (k * 7) and unit-normalize onto S^{d_form - 1} */
        int df = (int)d_form;
        double hf_sq = 0.0;
        for (int c = tid; c < df; c += 128) {
            double acc = (double)nw[0] * (double)scar_dev_sanitize(d_form_poles[(size_t)id0 * (size_t)df + (size_t)c]);
            #pragma unroll
            for (int l = 0; l < 6; ++l) {
                int lid = lag_ids[l];
                if (lid >= 0) {
                    int sc = scar_dev_rolled64_col(c, (l + 1) * 7);
                    acc += (double)nw[l + 1] * (double)scar_dev_sanitize(d_form_poles[(size_t)lid * (size_t)df + (size_t)sc]);
                }
            }
            if (rep1) acc += 0.42 * (double)scar_dev_sanitize(d_form_poles[(size_t)id0 * (size_t)df + (size_t)scar_dev_rolled64_col(c, 5)]);
            if (rep2) acc += 0.38 * (double)scar_dev_sanitize(d_form_poles[(size_t)id0 * (size_t)df + (size_t)scar_dev_rolled64_col(c, 13)]);
            if (rep3) acc += 0.34 * (double)scar_dev_sanitize(d_form_poles[(size_t)id0 * (size_t)df + (size_t)scar_dev_rolled64_col(c, 21)]);
            hf_sq += acc * acc;
        }
        hf_sq = scar_warp_reduce_sum_f64(hf_sq);
        if (lane == 0) sd_red[warp] = hf_sq;
        __syncthreads();
        if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
        __syncthreads();
        double inv_hf = (sd_red[0] > 1e-300) ? (1.0 / sqrt(sd_red[0])) : 0.0;
        for (int c = tid; c < df; c += 128) {
            double acc = (double)nw[0] * (double)scar_dev_sanitize(d_form_poles[(size_t)id0 * (size_t)df + (size_t)c]);
            #pragma unroll
            for (int l = 0; l < 6; ++l) {
                int lid = lag_ids[l];
                if (lid >= 0) {
                    int sc = scar_dev_rolled64_col(c, (l + 1) * 7);
                    acc += (double)nw[l + 1] * (double)scar_dev_sanitize(d_form_poles[(size_t)lid * (size_t)df + (size_t)sc]);
                }
            }
            if (rep1) acc += 0.42 * (double)scar_dev_sanitize(d_form_poles[(size_t)id0 * (size_t)df + (size_t)scar_dev_rolled64_col(c, 5)]);
            if (rep2) acc += 0.38 * (double)scar_dev_sanitize(d_form_poles[(size_t)id0 * (size_t)df + (size_t)scar_dev_rolled64_col(c, 13)]);
            if (rep3) acc += 0.34 * (double)scar_dev_sanitize(d_form_poles[(size_t)id0 * (size_t)df + (size_t)scar_dev_rolled64_col(c, 21)]);
            hf_dst[c] = scar_dev_clamp_f64_to_f32(acc * inv_hf);
        }
        __syncthreads();

        /* 2. Compute hw_acc + delimiter-masked morpheme_span (s*3, decay 0.88^s, mix 0.28) */
        int dw = (int)d_world;
        double hw_sq = 0.0;
        double ms_sq = 0.0;
        for (int c = tid; c < dw; c += 128) {
            double acc = (double)nw[0] * (double)scar_dev_sanitize(d_world_poles[(size_t)id0 * (size_t)dw + (size_t)c]);
            #pragma unroll
            for (int l = 0; l < 6; ++l) {
                int lid = lag_ids[l];
                if (lid >= 0) {
                    int sc = scar_dev_rolled64_col(c, (l + 1) * 7);
                    acc += (double)nw[l + 1] * (double)scar_dev_sanitize(d_world_poles[(size_t)lid * (size_t)dw + (size_t)sc]);
                }
            }
            if (rep1) acc += 0.42 * (double)scar_dev_sanitize(d_world_poles[(size_t)id0 * (size_t)dw + (size_t)scar_dev_rolled64_col(c, 5)]);
            if (rep2) acc += 0.38 * (double)scar_dev_sanitize(d_world_poles[(size_t)id0 * (size_t)dw + (size_t)scar_dev_rolled64_col(c, 13)]);
            if (rep3) acc += 0.34 * (double)scar_dev_sanitize(d_world_poles[(size_t)id0 * (size_t)dw + (size_t)scar_dev_rolled64_col(c, 21)]);

            double ms = 0.0;
            float dec = 1.0f;
            for (int s = 0; s < span_len; ++s) {
                int sc = scar_dev_rolled64_col(c, s * 3);
                ms += (double)dec * (double)scar_dev_sanitize(d_world_poles[(size_t)span_ids[s] * (size_t)dw + (size_t)sc]);
                dec *= 0.88f;
            }
            hw_sq += acc * acc;
            ms_sq += ms * ms;
        }
        hw_sq = scar_warp_reduce_sum_f64(hw_sq);
        if (lane == 0) sd_red[warp] = hw_sq;
        __syncthreads();
        if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
        __syncthreads();
        double inv_hw0 = (sd_red[0] > 1e-300) ? (1.0 / sqrt(sd_red[0])) : 0.0;
        __syncthreads();

        ms_sq = scar_warp_reduce_sum_f64(ms_sq);
        if (lane == 0) sd_red[warp] = ms_sq;
        __syncthreads();
        if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
        __syncthreads();
        double inv_ms = (sd_red[0] > 1e-300) ? (0.28 / sqrt(sd_red[0])) : 0.0;
        __syncthreads();

        double hw_tot_sq = 0.0;
        for (int c = tid; c < dw; c += 128) {
            double acc = (double)nw[0] * (double)scar_dev_sanitize(d_world_poles[(size_t)id0 * (size_t)dw + (size_t)c]);
            #pragma unroll
            for (int l = 0; l < 6; ++l) {
                int lid = lag_ids[l];
                if (lid >= 0) {
                    int sc = scar_dev_rolled64_col(c, (l + 1) * 7);
                    acc += (double)nw[l + 1] * (double)scar_dev_sanitize(d_world_poles[(size_t)lid * (size_t)dw + (size_t)sc]);
                }
            }
            if (rep1) acc += 0.42 * (double)scar_dev_sanitize(d_world_poles[(size_t)id0 * (size_t)dw + (size_t)scar_dev_rolled64_col(c, 5)]);
            if (rep2) acc += 0.38 * (double)scar_dev_sanitize(d_world_poles[(size_t)id0 * (size_t)dw + (size_t)scar_dev_rolled64_col(c, 13)]);
            if (rep3) acc += 0.34 * (double)scar_dev_sanitize(d_world_poles[(size_t)id0 * (size_t)dw + (size_t)scar_dev_rolled64_col(c, 21)]);

            double ms = 0.0;
            if (inv_ms > 0.0) {
                float dec = 1.0f;
                for (int s = 0; s < span_len; ++s) {
                    int sc = scar_dev_rolled64_col(c, s * 3);
                    ms += (double)dec * (double)scar_dev_sanitize(d_world_poles[(size_t)span_ids[s] * (size_t)dw + (size_t)sc]);
                    dec *= 0.88f;
                }
            }
            float comb = scar_dev_clamp_f64_to_f32(acc * inv_hw0 + ms * inv_ms);
            hw_dst[c] = comb;
            hw_tot_sq += (double)comb * (double)comb;
        }
        hw_tot_sq = scar_warp_reduce_sum_f64(hw_tot_sq);
        if (lane == 0) sd_red[warp] = hw_tot_sq;
        __syncthreads();
        if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
        __syncthreads();
        double inv_hwt = (sd_red[0] > 1e-300) ? (1.0 / sqrt(sd_red[0])) : 0.0;
        for (int c = tid; c < dw; c += 128) {
            hw_dst[c] = scar_dev_clamp_f64_to_f32((double)hw_dst[c] * inv_hwt);
        }
        __syncthreads();
    }
}

/*
 * Pass 1B (M5.2 Zero-Atomic Dekker-WMMA Reflex Pipeline):
 *   1. scar_reflex_pole_invnorm_kernel: exact FP64 1/||reflex_poles[v]||_2 across [1e-42, +-FLT_MAX]
 *   2. scar_reflex_build_hf_prev_kernel: causal hf_prev [B*T, d_form] (with t==0 history lags + rep1..3)
 *   3. scar_reflex_cos_gemm_fwd_kernel: 2-Slice FP16 Dekker-WMMA cosines [B*T, V] = hf_prev @ unit(reflex_poles)^T
 *   4. scar_frontend_reflex_tsallis_and_dz_kernel: arbitrary-V Tsallis-1.5 surprise + loss + reflex_temp grad + dz_val
 *   5. scar_reflex_grad_hf_gemm_bwd_kernel & scar_reflex_grad_poles_gemm_bwd_kernel + tangent projection (0 pole atomicAdds!)
 */
__global__ void scar_reflex_pole_invnorm_kernel(
    const float* __restrict__ d_reflex_poles, /* [V, d_form] */
    double* __restrict__ d_inv_pn_f64_out,    /* [V] */
    uint32_t V,
    uint32_t d_form
) {
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd_sum[4];

    #pragma unroll 1
    for (uint32_t v = (uint32_t)blockIdx.x; v < V; v += (uint32_t)gridDim.x) {
        const float* r_pole = d_reflex_poles + (size_t)v * (size_t)d_form;
        double pole_sq = 0.0;
        for (uint32_t c = (uint32_t)tid; c < d_form; c += 128u) {
            double pv = (double)scar_dev_sanitize(r_pole[c]);
            pole_sq += pv * pv;
        }
        pole_sq = scar_warp_reduce_sum_f64(pole_sq);
        if (lane == 0) sd_sum[warp] = pole_sq;
        __syncthreads();
        if (tid == 0) {
            double tot = sd_sum[0] + sd_sum[1] + sd_sum[2] + sd_sum[3];
            d_inv_pn_f64_out[v] = (tot > 1e-300) ? (1.0 / sqrt(tot)) : 0.0;
        }
        __syncthreads();
    }
}

__global__ void scar_reflex_build_hf_prev_kernel(
    const uint8_t* __restrict__ d_recent_bytes, /* [B, 64] */
    const uint32_t* __restrict__ d_recent_len,  /* [B] */
    const float* __restrict__ d_form_poles,     /* [V, d_form] */
    const float* __restrict__ d_hf_bytes,       /* [B * T, d_form] */
    const float* __restrict__ d_head_scalars,   /* [16] */
    float* __restrict__ d_hf_prev_out,          /* [B * T, d_form] */
    uint32_t B,
    uint32_t T,
    uint32_t d_form,
    uint32_t V
) {
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd_sum[4];

    const int k_all_lags[7] = {0, 1, 2, 3, 5, 8, 13};
    const float k_def_nw[7] = {0.40f, 0.20f, 0.13f, 0.10f, 0.07f, 0.06f, 0.04f};
    float nw[7];
    #pragma unroll
    for (int k = 0; k < 7; ++k) {
        nw[k] = d_head_scalars ? scar_dev_sanitize(d_head_scalars[6 + k]) : k_def_nw[k];
    }

    int v_mod = (int)((V >= 2u) ? V : 256u);
    int df = (int)d_form;
    size_t bt_tot = (size_t)B * (size_t)T;

    #pragma unroll 1
    for (size_t bt_idx = (size_t)blockIdx.x; bt_idx < bt_tot; bt_idx += (size_t)gridDim.x) {
        uint32_t b = (uint32_t)(bt_idx / (size_t)T);
        uint32_t t = (uint32_t)(bt_idx - (size_t)b * (size_t)T);
        float* dst = d_hf_prev_out + bt_idx * (size_t)d_form;

        if (t > 0u) {
            const float* src = d_hf_bytes + (bt_idx - 1ULL) * (size_t)d_form;
            for (int c = tid; c < df; c += 128) {
                dst[c] = scar_dev_sanitize(src[c]);
            }
            continue;
        }

        int r_len = d_recent_len ? (int)(d_recent_len[b] <= 64u ? d_recent_len[b] : 64u) : 0;
        if (r_len <= 0) {
            for (int c = tid; c < df; c += 128) {
                dst[c] = 0.0f;
            }
            continue;
        }

        const uint8_t* row_r = d_recent_bytes ? (d_recent_bytes + (size_t)b * 64ULL) : nullptr;
        int h0  = (r_len >= 1 && row_r) ? (int)row_r[r_len - 1] : -1;
        int hm1 = (r_len >= 2 && row_r) ? (int)row_r[r_len - 2] : -1;
        int hm2 = (r_len >= 3 && row_r) ? (int)row_r[r_len - 3] : -1;
        int hm3 = (r_len >= 4 && row_r) ? (int)row_r[r_len - 4] : -1;
        bool h_rep1 = (h0 >= 0 && hm1 >= 0 && h0 == hm1);
        bool h_rep2 = h_rep1 && (hm2 >= 0 && hm1 == hm2);
        bool h_rep3 = h_rep2 && (hm3 >= 0 && hm2 == hm3);
        int h0_v = (h0 >= 0) ? (h0 % v_mod) : 0;

        double h_sq = 0.0;
        for (int c = tid; c < df; c += 128) {
            double acc = 0.0;
            for (int k = 0; k < 7; ++k) {
                int pos = -1 - k_all_lags[k];
                if (row_r && r_len + pos >= 0) {
                    int tok = ((int)row_r[r_len + pos]) % v_mod;
                    int sc = scar_dev_rolled64_col(c, k * 7);
                    acc += (double)nw[k] * (double)scar_dev_sanitize(d_form_poles[(size_t)tok * (size_t)df + (size_t)sc]);
                }
            }
            if (h_rep1) acc += 0.42 * (double)scar_dev_sanitize(d_form_poles[(size_t)h0_v * (size_t)df + (size_t)scar_dev_rolled64_col(c, 5)]);
            if (h_rep2) acc += 0.38 * (double)scar_dev_sanitize(d_form_poles[(size_t)h0_v * (size_t)df + (size_t)scar_dev_rolled64_col(c, 13)]);
            if (h_rep3) acc += 0.34 * (double)scar_dev_sanitize(d_form_poles[(size_t)h0_v * (size_t)df + (size_t)scar_dev_rolled64_col(c, 21)]);
            h_sq += acc * acc;
        }
        h_sq = scar_warp_reduce_sum_f64(h_sq);
        if (lane == 0) sd_sum[warp] = h_sq;
        __syncthreads();
        if (tid == 0) {
            sd_sum[0] = sd_sum[0] + sd_sum[1] + sd_sum[2] + sd_sum[3];
        }
        __syncthreads();
        double inv_hist_n = (sd_sum[0] > 1e-300) ? (1.0 / sqrt(sd_sum[0])) : 0.0;

        for (int c = tid; c < df; c += 128) {
            double acc = 0.0;
            for (int k = 0; k < 7; ++k) {
                int pos = -1 - k_all_lags[k];
                if (row_r && r_len + pos >= 0) {
                    int tok = ((int)row_r[r_len + pos]) % v_mod;
                    int sc = scar_dev_rolled64_col(c, k * 7);
                    acc += (double)nw[k] * (double)scar_dev_sanitize(d_form_poles[(size_t)tok * (size_t)df + (size_t)sc]);
                }
            }
            if (h_rep1) acc += 0.42 * (double)scar_dev_sanitize(d_form_poles[(size_t)h0_v * (size_t)df + (size_t)scar_dev_rolled64_col(c, 5)]);
            if (h_rep2) acc += 0.38 * (double)scar_dev_sanitize(d_form_poles[(size_t)h0_v * (size_t)df + (size_t)scar_dev_rolled64_col(c, 13)]);
            if (h_rep3) acc += 0.34 * (double)scar_dev_sanitize(d_form_poles[(size_t)h0_v * (size_t)df + (size_t)scar_dev_rolled64_col(c, 21)]);
            dst[c] = scar_dev_clamp_f64_to_f32(acc * inv_hist_n);
        }
        __syncthreads();
    }
}

__global__ void scar_reflex_cos_gemm_fwd_kernel(
    const float* __restrict__ d_hf_prev,        /* [bt_tot, d_form] */
    const float* __restrict__ d_reflex_poles,   /* [V, d_form] */
    const double* __restrict__ d_inv_pn_f64,    /* [V] */
    float* __restrict__ d_cos_out,              /* [bt_tot, V] */
    size_t bt_tot,
    uint32_t V,
    uint32_t d_form
) {
    int tid = (int)threadIdx.x; /* 128 threads */
    size_t m0 = (size_t)blockIdx.x * 32ULL;
    if (m0 >= bt_tot) return;

    __shared__ ScarDekkerWmmaSmem32x32K64 sm;

    #pragma unroll 1
    for (uint32_t n0 = blockIdx.y * 32u; n0 < V; n0 += gridDim.y * 32u) {
        double acc8[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        #pragma unroll 1
        for (uint32_t k0 = 0u; k0 < d_form; k0 += 64u) {
            #pragma unroll
            for (int idx = tid; idx < 2048; idx += 128) {
                int r = idx >> 6;
                int c = idx & 63;
                size_t gm = m0 + (size_t)r;
                uint32_t gk = k0 + (uint32_t)c;
                sm.a.f_stage[r][c] = (gm < bt_tot && gk < d_form)
                                         ? scar_dev_sanitize(d_hf_prev[gm * (size_t)d_form + (size_t)gk])
                                         : 0.0f;
                uint32_t gn = n0 + (uint32_t)r;
                sm.b.f_stage[r][c] = (gn < V && gk < d_form)
                                         ? scar_dev_sanitize(d_reflex_poles[(size_t)gn * (size_t)d_form + (size_t)gk])
                                         : 0.0f;
            }
            scar_dev_dekker_wmma_step_32x32_k64(sm, acc8, tid, 0);
        }

        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int idx = tid + u * 128;
            size_t gm = m0 + (size_t)(idx >> 5);
            uint32_t gv = n0 + (uint32_t)(idx & 31);
            if (gm < bt_tot && gv < V) {
                d_cos_out[gm * (size_t)V + (size_t)gv] = scar_dev_clamp_f64_to_f32(acc8[u] * d_inv_pn_f64[gv]);
            }
        }
    }
}

__global__ void scar_frontend_reflex_tsallis_and_dz_kernel(
    const uint8_t* __restrict__ d_batch_bytes,  /* [B, T] */
    const uint32_t* __restrict__ d_recent_len,  /* [B] */
    const double* __restrict__ d_inv_pn_f64,    /* [V] */
    const float* __restrict__ d_head_scalars,   /* [16] */
    float* __restrict__ d_cos_in_gp_out,        /* [B * T, V] cos_v in -> gp_val out when need_bwd_mat */
    float* __restrict__ d_surprise_out,         /* [B * T] */
    float* __restrict__ d_loss_reflex_accum,    /* [1] or NULL */
    float* __restrict__ d_grad_reflex_temp,     /* [1] or NULL */
    uint32_t B,
    uint32_t T,
    uint32_t V,
    int need_bwd_mat
) {
    if (V < 2u) return;
    int tid = (int)threadIdx.x; /* 256 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ float s_fmax[8];
    __shared__ double sd_sum[8];

    float r_temp = d_head_scalars ? scar_dev_sanitize(d_head_scalars[5]) : 8.0f;
    double bt_ref_denom = (double)B * (double)((T > 1u) ? (T - 1u) : 1u);
    float inv_bt = (float)(1.0 / bt_ref_denom);
    double reflex_pole_cap = 0.02 * (double)FLT_MAX / bt_ref_denom;
    int v_mod = (int)V;

    size_t bt_tot = (size_t)B * (size_t)T;
    #pragma unroll 1
    for (size_t bt_idx = (size_t)blockIdx.x; bt_idx < bt_tot; bt_idx += (size_t)gridDim.x) {
        uint32_t b = (uint32_t)(bt_idx / (size_t)T);
        uint32_t t = (uint32_t)(bt_idx - (size_t)b * (size_t)T);
        float* z_buf = d_cos_in_gp_out + bt_idx * (size_t)V;

        int r_len = d_recent_len ? (int)(d_recent_len[b] <= 64u ? d_recent_len[b] : 64u) : 0;
        if (t == 0u && r_len <= 0) {
            if (tid == 0) d_surprise_out[bt_idx] = 1.0f;
            if (need_bwd_mat) {
                for (uint32_t v_idx = (uint32_t)tid; v_idx < V; v_idx += 256u) {
                    z_buf[v_idx] = 0.0f;
                }
            }
            __syncthreads();
            continue;
        }

        float local_max = -FLT_MAX;
        for (uint32_t v_idx = (uint32_t)tid; v_idx < V; v_idx += 256u) {
            float z_v = scar_dev_sanitize((float)((double)r_temp * (double)scar_dev_sanitize(z_buf[v_idx])));
            if (z_v > local_max) local_max = z_v;
        }
        float wmax = scar_warp_reduce_max(local_max);
        if (lane == 0) s_fmax[warp] = wmax;
        __syncthreads();
        if (tid == 0) {
            float gm = s_fmax[0];
            for (int w = 1; w < 8; ++w) gm = fmaxf(gm, s_fmax[w]);
            s_fmax[0] = gm;
        }
        __syncthreads();
        double zmax = (double)s_fmax[0];

        double lo = -2.0;
        double hi = -2.0 / sqrt((double)V);
        #pragma unroll 1
        for (int it = 0; it < 34; ++it) {
            double mid = 0.5 * (lo + hi);
            double p_loc = 0.0;
            for (uint32_t v_idx = (uint32_t)tid; v_idx < V; v_idx += 256u) {
                double zi = (double)scar_dev_sanitize((float)((double)r_temp * (double)scar_dev_sanitize(z_buf[v_idx]))) - zmax;
                double u = 0.5 * (zi - mid);
                if (u > 0.0) p_loc += u * u;
            }
            p_loc = scar_warp_reduce_sum_f64(p_loc);
            if (lane == 0) sd_sum[warp] = p_loc;
            __syncthreads();
            if (tid == 0) {
                double tot = 0.0;
                for (int w = 0; w < 8; ++w) tot += sd_sum[w];
                sd_sum[0] = tot;
            }
            __syncthreads();
            if (sd_sum[0] > 1.0) lo = mid; else hi = mid;
            __syncthreads();
        }
        double tau_star = 0.5 * (lo + hi);
        double p_sum = 0.0;
        double u3_sum = 0.0;
        for (uint32_t v_idx = (uint32_t)tid; v_idx < V; v_idx += 256u) {
            double zi = (double)scar_dev_sanitize((float)((double)r_temp * (double)scar_dev_sanitize(z_buf[v_idx]))) - zmax;
            double u_v = 0.5 * (zi - tau_star);
            if (u_v > 0.0) {
                double pr = u_v * u_v;
                p_sum += pr;
                u3_sum += pr * u_v;
            }
        }
        p_sum = scar_warp_reduce_sum_f64(p_sum);
        if (lane == 0) sd_sum[warp] = p_sum;
        __syncthreads();
        if (tid == 0) {
            double tot = 0.0;
            for (int w = 0; w < 8; ++w) tot += sd_sum[w];
            sd_sum[0] = (tot > 1e-15) ? tot : 1.0;
        }
        __syncthreads();
        double p_denom = sd_sum[0];
        __syncthreads();

        int tgt = ((int)d_batch_bytes[bt_idx]) % v_mod;
        for (uint32_t v_idx = (uint32_t)tid; v_idx < V; v_idx += 256u) {
            if ((int)v_idx == tgt) {
                double zi = (double)scar_dev_sanitize((float)((double)r_temp * (double)scar_dev_sanitize(z_buf[v_idx]))) - zmax;
                double u_v = 0.5 * (zi - tau_star);
                float p_tgt = (u_v > 0.0) ? (float)((u_v * u_v) / p_denom) : 0.0f;
                float s_raw = fminf(1.0f, fmaxf(0.0f, 1.0f - p_tgt));
                d_surprise_out[bt_idx] = s_raw;
            }
        }

        if (t == 0u) {
            if (need_bwd_mat) {
                for (uint32_t v_idx = (uint32_t)tid; v_idx < V; v_idx += 256u) {
                    z_buf[v_idx] = 0.0f;
                }
            }
            __syncthreads();
            continue;
        }

        if (d_loss_reflex_accum || d_grad_reflex_temp || need_bwd_mat) {
            u3_sum = scar_warp_reduce_sum_f64(u3_sum);
            if (lane == 0) sd_sum[warp] = u3_sum;
            __syncthreads();
            if (tid == 0) {
                double tot3 = 0.0;
                for (int w = 0; w < 8; ++w) tot3 += sd_sum[w];
                sd_sum[0] = tot3;
            }
            __syncthreads();
            double u3_tot = sd_sum[0];

            double g_rtemp_loc = 0.0;
            for (uint32_t v_idx = (uint32_t)tid; v_idx < V; v_idx += 256u) {
                double cos_v_d = (double)scar_dev_sanitize(z_buf[v_idx]);
                double zi = (double)scar_dev_sanitize((float)((double)r_temp * cos_v_d)) - zmax;
                double u_v = 0.5 * (zi - tau_star);
                float p_v = (u_v > 0.0) ? (float)((u_v * u_v) / p_denom) : 0.0f;
                if ((int)v_idx == tgt && d_loss_reflex_accum) {
                    double loss_r = tau_star + (2.0 / 3.0) * u3_tot - zi + (4.0 / 3.0);
                    double loss_c = fmin(fmax(loss_r, 0.0), 1.0e34);
                    atomicAdd(d_loss_reflex_accum, scar_dev_clamp_f64_to_f32(loss_c * (double)inv_bt));
                }
                double gz_d = 0.15 * (double)inv_bt * ((double)p_v - (((int)v_idx == tgt) ? 1.0 : 0.0));
                if (d_grad_reflex_temp) {
                    g_rtemp_loc += gz_d * cos_v_d;
                }
                if (need_bwd_mat) {
                    double dz_d = gz_d * (double)r_temp;
                    double inv_pn_d = d_inv_pn_f64[v_idx];
                    float dz_val = (fabs(dz_d) > 1e-18 && inv_pn_d > 0.0)
                                       ? scar_dev_clamp_f64_to_f32(fmin(fmax(dz_d, -reflex_pole_cap), reflex_pole_cap))
                                       : 0.0f;
                    z_buf[v_idx] = dz_val;
                }
            }

            if (d_grad_reflex_temp) {
                g_rtemp_loc = scar_warp_reduce_sum_f64(g_rtemp_loc);
                if (lane == 0) sd_sum[warp] = g_rtemp_loc;
                __syncthreads();
                if (tid == 0) {
                    double rt_tot = 0.0;
                    for (int w = 0; w < 8; ++w) rt_tot += sd_sum[w];
                    double rt_cap = 0.02 * (double)FLT_MAX / bt_ref_denom;
                    float g_rt = scar_dev_clamp_f64_to_f32(fmin(fmax(rt_tot, -rt_cap), rt_cap));
                    if (fabsf(g_rt) > 1e-20f) {
                        atomicAdd(d_grad_reflex_temp, g_rt);
                    }
                }
            }
        }
        __syncthreads();
    }
}

/* Zero-atomic causal shift GEMM: d_reflex_grad_hf[dst_bt, :] += dz[dst_bt + 1, :] @ unit(d_reflex_poles) (for t_dst + 1 < T) */
__global__ void scar_reflex_grad_hf_gemm_bwd_kernel(
    const float* __restrict__ d_dz_mat,         /* [bt_tot, V] */
    const float* __restrict__ d_reflex_poles,   /* [V, d_form] */
    const double* __restrict__ d_inv_pn_f64,    /* [V] */
    float* __restrict__ d_reflex_grad_hf,       /* [bt_tot, d_form] */
    size_t bt_tot,
    uint32_t T,
    uint32_t V,
    uint32_t d_form
) {
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    size_t m0 = (size_t)blockIdx.x * 32ULL;
    if (m0 >= bt_tot || T <= 1u) return;

    __shared__ ScarDekkerWmmaSmem32x32K64 sm;

    #pragma unroll 1
    for (uint32_t n0 = blockIdx.y * 32u; n0 < d_form; n0 += gridDim.y * 32u) {
        double acc8[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        #pragma unroll 1
        for (uint32_t k0 = 0u; k0 < V; k0 += 64u) {
            #pragma unroll
            for (int idx = tid; idx < 2048; idx += 128) {
                int r = idx >> 6;
                int c = idx & 63;
                size_t dst_bt = m0 + (size_t)r;
                uint32_t t_dst = (uint32_t)(dst_bt % (size_t)T);
                uint32_t gv = k0 + (uint32_t)c;
                sm.a.f_stage[r][c] = (dst_bt < bt_tot && (t_dst + 1u) < T && gv < V)
                                         ? scar_dev_sanitize(d_dz_mat[(dst_bt + 1ULL) * (size_t)V + (size_t)gv])
                                         : 0.0f;
            }
            /* Coalesced transposed load of unit pole u_v[c] in [-1, +1] into sm.b.f_stage[lane][k] */
            uint32_t gc_lane = n0 + (uint32_t)lane;
            #pragma unroll
            for (int k = warp; k < 64; k += 4) {
                uint32_t gv = k0 + (uint32_t)k;
                float u_vc = 0.0f;
                if (gv < V && gc_lane < d_form) {
                    double pv = (double)scar_dev_sanitize(d_reflex_poles[(size_t)gv * (size_t)d_form + (size_t)gc_lane]);
                    u_vc = scar_dev_clamp_f64_to_f32(pv * d_inv_pn_f64[gv]);
                }
                sm.b.f_stage[lane][k] = u_vc;
            }
            scar_dev_dekker_wmma_step_32x32_k64(sm, acc8, tid, 0);
        }

        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int idx = tid + u * 128;
            size_t dst_bt = m0 + (size_t)(idx >> 5);
            uint32_t gc = n0 + (uint32_t)(idx & 31);
            if (dst_bt < bt_tot && gc < d_form) {
                uint32_t t_dst = (uint32_t)(dst_bt % (size_t)T);
                if ((t_dst + 1u) < T && acc8[u] != 0.0) {
                    size_t off = dst_bt * (size_t)d_form + (size_t)gc;
                    d_reflex_grad_hf[off] = scar_dev_clamp_f64_to_f32((double)scar_dev_sanitize(d_reflex_grad_hf[off]) + acc8[u]);
                }
            }
        }
    }
}

/* Zero-atomic TN GEMM: d_gpoles_unscaled_out [V, d_form] = dz^T @ hf_prev */
__global__ void scar_reflex_grad_poles_gemm_bwd_kernel(
    const float* __restrict__ d_dz_mat,           /* [bt_tot, V] (0 on t == 0) */
    const float* __restrict__ d_hf_prev,          /* [bt_tot, d_form] */
    float* __restrict__ d_gpoles_unscaled_out,    /* [V, d_form] */
    size_t bt_tot,
    uint32_t V,
    uint32_t d_form
) {
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    if (bt_tot == 0ULL) return;

    __shared__ ScarDekkerWmmaSmem32x32K64 sm;

    #pragma unroll 1
    for (uint32_t v0 = blockIdx.x * 32u; v0 < V; v0 += gridDim.x * 32u) {
        #pragma unroll 1
        for (uint32_t c0 = blockIdx.y * 32u; c0 < d_form; c0 += gridDim.y * 32u) {
            double acc8[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            uint32_t gv_lane = v0 + (uint32_t)lane;
            uint32_t gc_lane = c0 + (uint32_t)lane;

            #pragma unroll 1
            for (size_t k0 = 0ULL; k0 < bt_tot; k0 += 64ULL) {
                #pragma unroll
                for (int k = warp; k < 64; k += 4) {
                    size_t gbt = k0 + (size_t)k;
                    sm.a.f_stage[lane][k] = (gbt < bt_tot && gv_lane < V)
                                                ? scar_dev_sanitize(d_dz_mat[gbt * (size_t)V + (size_t)gv_lane])
                                                : 0.0f;
                    sm.b.f_stage[lane][k] = (gbt < bt_tot && gc_lane < d_form)
                                                ? scar_dev_sanitize(d_hf_prev[gbt * (size_t)d_form + (size_t)gc_lane])
                                                : 0.0f;
                }
                scar_dev_dekker_wmma_step_32x32_k64(sm, acc8, tid, 0);
            }

            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                int idx = tid + u * 128;
                uint32_t gv = v0 + (uint32_t)(idx >> 5);
                uint32_t gc = c0 + (uint32_t)(idx & 31);
                if (gv < V && gc < d_form) {
                    size_t off = (size_t)gv * (size_t)d_form + (size_t)gc;
                    d_gpoles_unscaled_out[off] = scar_dev_clamp_f64_to_f32(acc8[u]);
                }
            }
        }
    }
}

/* Exact Riemannian tangent projection P_{u_v^\perp}(g_v) = inv_pn * (g_un - <g_un, u_v> u_v) onto T_{u_v} S^{d_form - 1},
 * uniformly row-scaled before float32 clamp & accumulated (+=) into d_reflex_grad_poles! */
__global__ void scar_reflex_project_poles_tangent_kernel(
    const float* __restrict__ d_gpoles_unscaled, /* [V, d_form] */
    const float* __restrict__ d_reflex_poles,    /* [V, d_form] */
    const double* __restrict__ d_inv_pn_f64,     /* [V] */
    float* __restrict__ d_reflex_grad_poles,     /* [V, d_form] accumulated += */
    uint32_t V,
    uint32_t d_form
) {
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd_sum[4];
    __shared__ double sd_max[4];

    #pragma unroll 1
    for (uint32_t v = (uint32_t)blockIdx.x; v < V; v += (uint32_t)gridDim.x) {
        double inv_pn = d_inv_pn_f64[v];
        if (!(inv_pn > 0.0)) continue;

        const float* g_un   = d_gpoles_unscaled + (size_t)v * (size_t)d_form;
        const float* r_pole = d_reflex_poles + (size_t)v * (size_t)d_form;
        float* g_dst        = d_reflex_grad_poles + (size_t)v * (size_t)d_form;

        double dot_gu = 0.0;
        for (uint32_t c = (uint32_t)tid; c < d_form; c += 128u) {
            double uc = (double)scar_dev_sanitize(r_pole[c]) * inv_pn;
            double gc = (double)scar_dev_sanitize(g_un[c]);
            dot_gu += gc * uc;
        }
        dot_gu = scar_warp_reduce_sum_f64(dot_gu);
        if (lane == 0) sd_sum[warp] = dot_gu;
        __syncthreads();
        if (tid == 0) {
            sd_sum[0] = sd_sum[0] + sd_sum[1] + sd_sum[2] + sd_sum[3];
        }
        __syncthreads();
        double f_dot = sd_sum[0];

        double loc_amax = 0.0;
        for (uint32_t c = (uint32_t)tid; c < d_form; c += 128u) {
            double uc = (double)scar_dev_sanitize(r_pole[c]) * inv_pn;
            double gc = (double)scar_dev_sanitize(g_un[c]);
            double gt = fabs(gc - f_dot * uc);
            if (gt > loc_amax) loc_amax = gt;
        }
        loc_amax = scar_warp_reduce_max_f64(loc_amax);
        if (lane == 0) sd_max[warp] = loc_amax;
        __syncthreads();
        if (tid == 0) {
            double rm = sd_max[0];
            for (int w = 1; w < 4; ++w) {
                if (sd_max[w] > rm) rm = sd_max[w];
            }
            sd_max[0] = rm;
        }
        __syncthreads();
        double row_amax = sd_max[0];
        double scale_v = (row_amax > 1e-300) ? fmin(inv_pn, (0.02 * (double)FLT_MAX) / row_amax) : 0.0;

        if (scale_v > 0.0) {
            for (uint32_t c = (uint32_t)tid; c < d_form; c += 128u) {
                double uc = (double)scar_dev_sanitize(r_pole[c]) * inv_pn;
                double gc = (double)scar_dev_sanitize(g_un[c]);
                double gt_scaled = (gc - f_dot * uc) * scale_v;
                g_dst[c] = scar_dev_clamp_f64_to_f32((double)scar_dev_sanitize(g_dst[c]) + gt_scaled);
            }
        }
        __syncthreads();
    }
}

/*
 * Pass 2A: Causal 0.80 FIR Closure + F2 Boundary Detection + Per-Row Pulse Count + Recent Ring Update!
 * Matches scar_engine_cpu.c:939-975 1-to-1!
 */
__global__ void scar_f2_row_boundaries_and_ring_kernel(
    const uint8_t* __restrict__ d_batch_bytes,  /* [B, T] */
    uint8_t* __restrict__ d_recent_bytes,       /* [B, 64] */
    uint32_t* __restrict__ d_recent_len,        /* [B] */
    float* __restrict__ d_f2_prev_s_raw,        /* [B] or NULL */
    uint32_t* __restrict__ d_f2_patch_len,      /* [B] or NULL */
    float* __restrict__ d_surprise_inout,       /* [B * T] s_raw -> s_fin */
    uint8_t* __restrict__ d_is_break_out,       /* [B * T] */
    int32_t* __restrict__ d_row_pulse_counts,   /* [B] */
    float coalesce_theta,
    uint32_t max_patch_bytes,
    int update_state_ring,
    uint32_t B,
    uint32_t T
) {
    uint32_t b = blockIdx.x;
    if (b >= B || threadIdx.x != 0) return;

    uint32_t max_p = (max_patch_bytes < 1u) ? 1u : max_patch_bytes;
    const uint8_t* b_row = d_batch_bytes + (size_t)b * (size_t)T;
    float* s_row         = d_surprise_inout + (size_t)b * (size_t)T;
    uint8_t* brk_row     = d_is_break_out + (size_t)b * (size_t)T;

    int32_t p_cnt = 0;
    uint32_t carry_len = d_f2_patch_len ? d_f2_patch_len[b] : 0u;
    float prev_s_raw   = d_f2_prev_s_raw ? scar_dev_clamp_finite(d_f2_prev_s_raw[b], 0.0f, 1.0f) : 0.0f;
    bool has_prior_win = (d_recent_len && d_recent_len[b] > 0u) || (carry_len > 0u);
    uint32_t patch_len = carry_len;

    for (uint32_t t = 0; t < T; ++t) {
        uint8_t id = b_row[t];
        float s_raw = scar_dev_clamp_finite(s_row[t], 0.0f, 1.0f);
        float s_base = (id <= 4u) ? fmaxf(s_raw, 0.82f) : s_raw;
        float s_fin = (t > 0u || has_prior_win) ? fmaxf(s_base, 0.80f * prev_s_raw) : s_base;
        prev_s_raw = s_raw;
        s_row[t] = s_fin;

        bool nat_brk = (s_fin >= coalesce_theta) || (id <= 4u) || (patch_len >= max_p);
        if (t == 0u) {
            brk_row[0] = 1u;
            patch_len = (has_prior_win && !nat_brk) ? (carry_len + 1u) : 1u;
            ++p_cnt;
        } else if (nat_brk) {
            brk_row[t] = 1u;
            patch_len = 1u;
            ++p_cnt;
        } else {
            brk_row[t] = 0u;
            ++patch_len;
        }
    }
    d_row_pulse_counts[b] = p_cnt;

    /* Update O(1) causal recent_bytes[b, 64] + F2 surprise/patch carry (delta_bytes == 0!) */
    if (update_state_ring && T > 0u) {
        if (d_f2_prev_s_raw) d_f2_prev_s_raw[b] = prev_s_raw;
        if (d_f2_patch_len)  d_f2_patch_len[b]  = patch_len;
        if (d_recent_bytes && d_recent_len) {
            uint8_t* r_buf = d_recent_bytes + (size_t)b * 64ULL;
            uint32_t old_len = d_recent_len[b];
            if (old_len > 64u) old_len = 64u;
            if (T >= 64u) {
                for (uint32_t i = 0; i < 64u; ++i) {
                    r_buf[i] = b_row[T - 64u + i];
                }
                d_recent_len[b] = 64u;
            } else {
                uint32_t total = old_len + T;
                uint32_t keep_old = (total > 64u) ? (64u - T) : old_len;
                uint32_t drop_old = old_len - keep_old;
                for (uint32_t i = 0; i < keep_old; ++i) {
                    r_buf[i] = r_buf[drop_old + i];
                }
                for (uint32_t i = 0; i < T; ++i) {
                    r_buf[keep_old + i] = b_row[i];
                }
                d_recent_len[b] = keep_old + T;
            }
        }
    }
}

/* Pass 2B: Cooperative 256-Thread Parallel Exclusive Prefix Scan of row_pulse_counts[B] -> pulse_offsets[B+1] & d_T_pulsos[0] */
__global__ void scar_f2_csr_offsets_scan_kernel(
    const int32_t* __restrict__ d_row_counts,
    int32_t* __restrict__ d_pulse_offsets,
    uint32_t* __restrict__ d_T_pulsos,
    uint32_t B
) {
    uint32_t tid  = threadIdx.x; /* 256 threads = 8 warps */
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    __shared__ int32_t s_warp_tot[8];
    __shared__ int32_t s_base_acc;

    if (tid == 0u) s_base_acc = 0;
    __syncthreads();

    for (uint32_t b0 = 0u; b0 < B; b0 += 256u) {
        uint32_t b = b0 + tid;
        int32_t val = (b < B) ? d_row_counts[b] : 0;
        int32_t incl = val;
        #pragma unroll
        for (uint32_t d = 1u; d <= 16u; d <<= 1u) {
            int32_t up = __shfl_up_sync(SCAR_FULL_WARP_MASK, incl, d);
            if (lane >= d) incl += up;
        }
        if (lane == 31u) s_warp_tot[warp] = incl;
        __syncthreads();

        if (warp == 0u) {
            int32_t wv = (lane < 8u) ? s_warp_tot[lane] : 0;
            #pragma unroll
            for (uint32_t d = 1u; d <= 4u; d <<= 1u) {
                int32_t up = __shfl_up_sync(SCAR_FULL_WARP_MASK, wv, d);
                if (lane >= d) wv += up;
            }
            if (lane < 8u) s_warp_tot[lane] = wv;
        }
        __syncthreads();

        int32_t warp_excl = (warp > 0u) ? s_warp_tot[warp - 1u] : 0;
        int32_t excl = s_base_acc + warp_excl + (incl - val);
        if (b < B) {
            d_pulse_offsets[b] = excl;
        }
        int32_t tile_tot = s_warp_tot[7];
        __syncthreads();
        if (tid == 0u) s_base_acc += tile_tot;
        __syncthreads();
    }

    if (tid == 0u) {
        int32_t tot = s_base_acc;
        d_pulse_offsets[B] = tot;
        d_T_pulsos[0] = (uint32_t)(tot > 0 ? tot : 0);
    }
}

/* Pass 2C: Cooperative 256-Thread Parallel Prefix Scan mapping byte_to_pulse[B * T] and pulse_start / pulse_end [T_pulsos] */
__global__ void scar_f2_build_pulse_spans_kernel(
    const uint8_t* __restrict__ d_is_break,     /* [B * T] */
    const int32_t* __restrict__ d_pulse_offsets,/* [B + 1] */
    int32_t* __restrict__ d_byte_to_pulse,      /* [B * T] */
    int32_t* __restrict__ d_pulse_start_idx,    /* [B * T] */
    int32_t* __restrict__ d_pulse_end_idx,      /* [B * T] */
    uint32_t B,
    uint32_t T
) {
    uint32_t b = blockIdx.x;
    if (b >= B || T == 0u) return;

    uint32_t tid  = threadIdx.x; /* 256 threads = 8 warps */
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    __shared__ int32_t s_warp_tot[8];
    __shared__ int32_t s_run_cnt;

    int32_t p_base = d_pulse_offsets[b];
    size_t row_off = (size_t)b * (size_t)T;
    if (tid == 0u) s_run_cnt = 0;
    __syncthreads();

    for (uint32_t t0 = 0u; t0 < T; t0 += 256u) {
        uint32_t t = t0 + tid;
        int32_t brk = (t < T && d_is_break[row_off + (size_t)t] != 0u) ? 1 : 0;
        int32_t incl = brk;
        #pragma unroll
        for (uint32_t d = 1u; d <= 16u; d <<= 1u) {
            int32_t up = __shfl_up_sync(SCAR_FULL_WARP_MASK, incl, d);
            if (lane >= d) incl += up;
        }
        if (lane == 31u) s_warp_tot[warp] = incl;
        __syncthreads();

        if (warp == 0u) {
            int32_t wv = (lane < 8u) ? s_warp_tot[lane] : 0;
            #pragma unroll
            for (uint32_t d = 1u; d <= 4u; d <<= 1u) {
                int32_t up = __shfl_up_sync(SCAR_FULL_WARP_MASK, wv, d);
                if (lane >= d) wv += up;
            }
            if (lane < 8u) s_warp_tot[lane] = wv;
        }
        __syncthreads();

        if (t < T) {
            int32_t warp_excl = (warp > 0u) ? s_warp_tot[warp - 1u] : 0;
            int32_t cur_p = p_base - 1 + s_run_cnt + warp_excl + incl;
            int32_t g_bt = (int32_t)(row_off + (size_t)t);
            if (brk) {
                if (cur_p > p_base) {
                    d_pulse_end_idx[cur_p - 1] = g_bt - 1;
                }
                d_pulse_start_idx[cur_p] = g_bt;
            }
            d_byte_to_pulse[g_bt] = cur_p;
        }
        int32_t tile_tot = s_warp_tot[7];
        __syncthreads();
        if (tid == 0u) s_run_cnt += tile_tot;
        __syncthreads();
    }

    if (tid == 0u && s_run_cnt > 0) {
        d_pulse_end_idx[p_base + s_run_cnt - 1] = (int32_t)(row_off + (size_t)(T - 1u));
    }
}

/* Pass 2D: Physical Compaction Kernel writing directly into [T_pulsos, D] (Zero [B, T, D] pool temp!) */
__global__ void scar_f2_compact_pulses_kernel(
    const uint8_t* __restrict__ d_batch_bytes,  /* [B * T] */
    const float* __restrict__ d_hf_bytes,       /* [B * T, d_form] */
    const float* __restrict__ d_hw_bytes,       /* [B * T, d_world] */
    const float* __restrict__ d_surprise_bytes, /* [B * T] */
    const int32_t* __restrict__ d_pulse_start,  /* [max_P] */
    const int32_t* __restrict__ d_pulse_end,    /* [max_P] */
    const uint32_t* __restrict__ d_T_pulsos,    /* [1] */
    float* __restrict__ d_pulse_hf_out,         /* [max_P, d_form] */
    float* __restrict__ d_pulse_hw_out,         /* [max_P, d_world] */
    float* __restrict__ d_pulse_surprise_out,   /* [max_P] */
    uint8_t* __restrict__ d_pulse_ctrl_out,     /* [max_P] or NULL */
    uint32_t d_form,
    uint32_t d_world
) {
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd_red[4];

    size_t n_pulses = (size_t)d_T_pulsos[0];
    for (size_t p = (size_t)blockIdx.x; p < n_pulses; p += (size_t)gridDim.x) {
        int32_t s_idx = d_pulse_start[p];
        int32_t e_idx = d_pulse_end[p];

        /* 1. Peak surprise across pulse span + pulse start control byte (matches scar_engine_cpu.c:1010-1017!) */
        if (tid == 0) {
            float p_surp = d_surprise_bytes[s_idx];
            for (int32_t j = s_idx + 1; j <= e_idx; ++j) {
                if (d_surprise_bytes[j] > p_surp) p_surp = d_surprise_bytes[j];
            }
            d_pulse_surprise_out[p] = p_surp;
            if (d_pulse_ctrl_out) {
                d_pulse_ctrl_out[p] = d_batch_bytes[s_idx];
            }
        }

        /* 2. Causal decay pool (0.85^(e_idx - j)) + unit-sphere projection for pulse_hf[p] */
        float* dst_hf = d_pulse_hf_out + p * (size_t)d_form;
        double hf_sq = 0.0;
        for (uint32_t c = (uint32_t)tid; c < d_form; c += 128u) {
            double acc = 0.0;
            float w = 1.0f;
            for (int32_t j = e_idx; j >= s_idx; --j) {
                acc += (double)w * (double)scar_dev_sanitize(d_hf_bytes[(size_t)j * (size_t)d_form + (size_t)c]);
                w *= 0.85f;
            }
            hf_sq += acc * acc;
        }
        hf_sq = scar_warp_reduce_sum_f64(hf_sq);
        if (lane == 0) sd_red[warp] = hf_sq;
        __syncthreads();
        if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
        __syncthreads();
        double inv_hf = (sd_red[0] > 1e-300) ? (1.0 / sqrt(sd_red[0])) : 0.0;
        for (uint32_t c = (uint32_t)tid; c < d_form; c += 128u) {
            double acc = 0.0;
            float w = 1.0f;
            for (int32_t j = e_idx; j >= s_idx; --j) {
                acc += (double)w * (double)scar_dev_sanitize(d_hf_bytes[(size_t)j * (size_t)d_form + (size_t)c]);
                w *= 0.85f;
            }
            dst_hf[c] = scar_dev_clamp_f64_to_f32(acc * inv_hf);
        }
        __syncthreads();

        /* 3. Causal decay pool (0.85^(e_idx - j)) + unit-sphere projection for pulse_hw[p] */
        float* dst_hw = d_pulse_hw_out + p * (size_t)d_world;
        double hw_sq = 0.0;
        for (uint32_t c = (uint32_t)tid; c < d_world; c += 128u) {
            double acc = 0.0;
            float w = 1.0f;
            for (int32_t j = e_idx; j >= s_idx; --j) {
                acc += (double)w * (double)scar_dev_sanitize(d_hw_bytes[(size_t)j * (size_t)d_world + (size_t)c]);
                w *= 0.85f;
            }
            hw_sq += acc * acc;
        }
        hw_sq = scar_warp_reduce_sum_f64(hw_sq);
        if (lane == 0) sd_red[warp] = hw_sq;
        __syncthreads();
        if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
        __syncthreads();
        double inv_hw = (sd_red[0] > 1e-300) ? (1.0 / sqrt(sd_red[0])) : 0.0;
        for (uint32_t c = (uint32_t)tid; c < d_world; c += 128u) {
            double acc = 0.0;
            float w = 1.0f;
            for (int32_t j = e_idx; j >= s_idx; --j) {
                acc += (double)w * (double)scar_dev_sanitize(d_hw_bytes[(size_t)j * (size_t)d_world + (size_t)c]);
                w *= 0.85f;
            }
            dst_hw[c] = scar_dev_clamp_f64_to_f32(acc * inv_hw);
        }
        __syncthreads();
    }
}

int cuda_frontend_f2_csr_fwd(
    const uint8_t* d_batch_bytes,
    uint8_t* d_recent_bytes,
    uint32_t* d_recent_len,
    const float* d_byte_form_poles,
    const float* d_byte_world_poles,
    const float* d_reflex_poles,
    const float* d_head_scalars,
    float f2_coalesce_theta,
    uint32_t f2_max_patch_bytes,
    int update_state_ring,
    float* d_hf_bytes_out,
    float* d_hw_bytes_out,
    float* d_surprise_bytes_out,
    uint8_t* d_is_break_out,
    int32_t* d_pulse_offsets_out,
    uint32_t* d_T_pulsos_out,
    int32_t* d_byte_to_pulse_out,
    int32_t* d_pulse_end_idx_out,
    float* d_pulse_hf_out,
    float* d_pulse_hw_out,
    float* d_pulse_surprise_out,
    float* d_reflex_grad_hf,
    float* d_reflex_grad_poles,
    float* d_loss_reflex_accum,
    uint32_t B,
    uint32_t T,
    uint32_t d_form,
    uint32_t d_world,
    cudaStream_t stream,
    uint8_t* d_pulse_ctrl_out,
    float* d_f2_prev_s_raw,
    uint32_t* d_f2_patch_len,
    int32_t* d_f2_work_i32,
    uint32_t vocab_size,
    float* d_grad_reflex_temp,
    float* d_reflex_z_ws,
    double* d_reflex_invn_ws,
    float* d_reflex_gpoles_ws
) {
    if (B == 0u || T == 0u) return 0;
    if (vocab_size < 2u || (uint64_t)B * (uint64_t)T > (uint64_t)INT32_MAX) return -1;

    size_t bt = (size_t)B * (size_t)T;
    int32_t* tmp_i32 = nullptr;
    int32_t* work_i32 = d_f2_work_i32;
    if (!work_i32) {
        SCAR_CUDA_CHECK(scar_cuda_malloc_async((void**)&tmp_i32, ((size_t)B + bt) * sizeof(int32_t), stream));
        work_i32 = tmp_i32;
    }
    float* tmp_z_ws = nullptr;
    float* z_ws = d_reflex_z_ws;
    if (!z_ws) {
        if (bt > (SIZE_MAX / sizeof(float)) / (size_t)vocab_size) {
            if (tmp_i32) scar_cuda_free_async(tmp_i32, stream);
            return -1;
        }
        cudaError_t zerr = scar_cuda_malloc_async((void**)&tmp_z_ws, bt * (size_t)vocab_size * sizeof(float), stream);
        if (zerr != cudaSuccess) {
            if (tmp_i32) scar_cuda_free_async(tmp_i32, stream);
            return -((int)zerr);
        }
        z_ws = tmp_z_ws;
    }
    double* tmp_invn_ws = nullptr;
    double* invn_ws = d_reflex_invn_ws;
    if (!invn_ws) {
        cudaError_t nerr = scar_cuda_malloc_async((void**)&tmp_invn_ws, (size_t)vocab_size * sizeof(double), stream);
        if (nerr != cudaSuccess) {
            if (tmp_z_ws) scar_cuda_free_async(tmp_z_ws, stream);
            if (tmp_i32) scar_cuda_free_async(tmp_i32, stream);
            return -((int)nerr);
        }
        invn_ws = tmp_invn_ws;
    }
    float* tmp_hf_prev = nullptr;
    float* hf_prev_ws = (d_pulse_hf_out != nullptr && d_pulse_hf_out != d_hf_bytes_out) ? d_pulse_hf_out : nullptr;
    if (!hf_prev_ws) {
        if (bt > (SIZE_MAX / sizeof(float)) / (size_t)((d_form > 0u) ? d_form : 1u)) {
            if (tmp_invn_ws) scar_cuda_free_async(tmp_invn_ws, stream);
            if (tmp_z_ws) scar_cuda_free_async(tmp_z_ws, stream);
            if (tmp_i32) scar_cuda_free_async(tmp_i32, stream);
            return -1;
        }
        cudaError_t herr = scar_cuda_malloc_async((void**)&tmp_hf_prev, bt * (size_t)((d_form > 0u) ? d_form : 1u) * sizeof(float), stream);
        if (herr != cudaSuccess) {
            if (tmp_invn_ws) scar_cuda_free_async(tmp_invn_ws, stream);
            if (tmp_z_ws) scar_cuda_free_async(tmp_z_ws, stream);
            if (tmp_i32) scar_cuda_free_async(tmp_i32, stream);
            return -((int)herr);
        }
        hf_prev_ws = tmp_hf_prev;
    }
    float* tmp_gp_ws = nullptr;
    float* gp_ws = (d_reflex_gpoles_ws != nullptr && d_reflex_gpoles_ws != d_reflex_grad_poles) ? d_reflex_gpoles_ws : nullptr;
    if (d_reflex_grad_poles != nullptr && d_form > 0u && T > 1u && !gp_ws) {
        if ((size_t)vocab_size > (SIZE_MAX / sizeof(float)) / (size_t)d_form) {
            if (tmp_hf_prev) scar_cuda_free_async(tmp_hf_prev, stream);
            if (tmp_invn_ws) scar_cuda_free_async(tmp_invn_ws, stream);
            if (tmp_z_ws) scar_cuda_free_async(tmp_z_ws, stream);
            if (tmp_i32) scar_cuda_free_async(tmp_i32, stream);
            return -1;
        }
        cudaError_t gperr = scar_cuda_malloc_async((void**)&tmp_gp_ws, (size_t)vocab_size * (size_t)d_form * sizeof(float), stream);
        if (gperr != cudaSuccess) {
            if (tmp_hf_prev) scar_cuda_free_async(tmp_hf_prev, stream);
            if (tmp_invn_ws) scar_cuda_free_async(tmp_invn_ws, stream);
            if (tmp_z_ws) scar_cuda_free_async(tmp_z_ws, stream);
            if (tmp_i32) scar_cuda_free_async(tmp_i32, stream);
            return -((int)gperr);
        }
        gp_ws = tmp_gp_ws;
    }
    auto cleanup_tmps = [&](cudaError_t primary_err) -> int {
        if (tmp_gp_ws) {
            cudaError_t ferr = scar_cuda_free_async(tmp_gp_ws, stream);
            if (primary_err == cudaSuccess) primary_err = ferr;
        }
        if (tmp_hf_prev) {
            cudaError_t ferr = scar_cuda_free_async(tmp_hf_prev, stream);
            if (primary_err == cudaSuccess) primary_err = ferr;
        }
        if (tmp_invn_ws) {
            cudaError_t ferr = scar_cuda_free_async(tmp_invn_ws, stream);
            if (primary_err == cudaSuccess) primary_err = ferr;
        }
        if (tmp_z_ws) {
            cudaError_t ferr = scar_cuda_free_async(tmp_z_ws, stream);
            if (primary_err == cudaSuccess) primary_err = ferr;
        }
        if (tmp_i32) {
            cudaError_t ferr = scar_cuda_free_async(tmp_i32, stream);
            if (primary_err == cudaSuccess) primary_err = ferr;
        }
        return (primary_err != cudaSuccess) ? -((int)primary_err) : 0;
    };

    int32_t* d_row_counts   = work_i32;
    int32_t* d_pulse_starts = work_i32 + B;

    uint32_t gx_bt = (bt > 2147483647ULL) ? 2147483647u : (uint32_t)bt;
    scar_frontend_byte_stem_fwd_kernel<<<gx_bt, 128, 0, stream>>>(
        d_batch_bytes, d_recent_bytes, d_recent_len,
        d_byte_form_poles, d_byte_world_poles, d_head_scalars,
        d_hf_bytes_out, d_hw_bytes_out, B, T, d_form, d_world, vocab_size
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return cleanup_tmps(err);

    uint32_t gx_v = (vocab_size > 65535u) ? 65535u : vocab_size;
    scar_reflex_pole_invnorm_kernel<<<gx_v, 128, 0, stream>>>(
        d_reflex_poles, invn_ws, vocab_size, d_form
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return cleanup_tmps(err);

    scar_reflex_build_hf_prev_kernel<<<gx_bt, 128, 0, stream>>>(
        d_recent_bytes, d_recent_len, d_byte_form_poles,
        d_hf_bytes_out, d_head_scalars, hf_prev_ws,
        B, T, d_form, vocab_size
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return cleanup_tmps(err);

    uint32_t tiles_bt = (uint32_t)((bt + 31ULL) / 32ULL);
    uint32_t tiles_v  = (vocab_size + 31u) / 32u;
    uint32_t gy_v     = (tiles_v > 65535u) ? 65535u : tiles_v;
    scar_reflex_cos_gemm_fwd_kernel<<<dim3(tiles_bt, gy_v, 1u), 128, 0, stream>>>(
        hf_prev_ws, d_reflex_poles, invn_ws, z_ws, bt, vocab_size, d_form
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return cleanup_tmps(err);

    int need_bwd_mat = ((d_reflex_grad_hf != nullptr || d_reflex_grad_poles != nullptr) && T > 1u) ? 1 : 0;
    scar_frontend_reflex_tsallis_and_dz_kernel<<<gx_bt, 256, 0, stream>>>(
        d_batch_bytes, d_recent_len, invn_ws, d_head_scalars,
        z_ws, d_surprise_bytes_out, d_loss_reflex_accum, d_grad_reflex_temp,
        B, T, vocab_size, need_bwd_mat
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return cleanup_tmps(err);

    if (need_bwd_mat && d_form > 0u) {
        uint32_t tiles_df = (d_form + 31u) / 32u;
        uint32_t gy_df    = (tiles_df > 65535u) ? 65535u : tiles_df;
        if (d_reflex_grad_hf != nullptr) {
            scar_reflex_grad_hf_gemm_bwd_kernel<<<dim3(tiles_bt, gy_df, 1u), 128, 0, stream>>>(
                z_ws, d_reflex_poles, invn_ws, d_reflex_grad_hf, bt, T, vocab_size, d_form
            );
            err = cudaGetLastError();
            if (err != cudaSuccess) return cleanup_tmps(err);
        }
        if (d_reflex_grad_poles != nullptr) {
            scar_reflex_grad_poles_gemm_bwd_kernel<<<dim3(gy_v, gy_df, 1u), 128, 0, stream>>>(
                z_ws, hf_prev_ws, gp_ws, bt, vocab_size, d_form
            );
            err = cudaGetLastError();
            if (err != cudaSuccess) return cleanup_tmps(err);

            scar_reflex_project_poles_tangent_kernel<<<gx_v, 128, 0, stream>>>(
                gp_ws, d_reflex_poles, invn_ws, d_reflex_grad_poles, vocab_size, d_form
            );
            err = cudaGetLastError();
            if (err != cudaSuccess) return cleanup_tmps(err);
        }
    }

    scar_f2_row_boundaries_and_ring_kernel<<<B, 32, 0, stream>>>(
        d_batch_bytes, d_recent_bytes, d_recent_len,
        d_f2_prev_s_raw, d_f2_patch_len,
        d_surprise_bytes_out, d_is_break_out, d_row_counts,
        f2_coalesce_theta, f2_max_patch_bytes, update_state_ring, B, T
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return cleanup_tmps(err);

    scar_f2_csr_offsets_scan_kernel<<<1, 256, 0, stream>>>(
        d_row_counts, d_pulse_offsets_out, d_T_pulsos_out, B
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return cleanup_tmps(err);

    scar_f2_build_pulse_spans_kernel<<<B, 256, 0, stream>>>(
        d_is_break_out, d_pulse_offsets_out, d_byte_to_pulse_out,
        d_pulse_starts, d_pulse_end_idx_out, B, T
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return cleanup_tmps(err);

    /* Launch grid-stride blocks; blocks >= d_T_pulsos_out[0] exit immediately (100% Zero-Sync!) */
    scar_f2_compact_pulses_kernel<<<gx_bt, 128, 0, stream>>>(
        d_batch_bytes, d_hf_bytes_out, d_hw_bytes_out, d_surprise_bytes_out,
        d_pulse_starts, d_pulse_end_idx_out, d_T_pulsos_out,
        d_pulse_hf_out, d_pulse_hw_out, d_pulse_surprise_out, d_pulse_ctrl_out,
        d_form, d_world
    );
    err = cudaGetLastError();
    return cleanup_tmps(err);
}

/* ============================================================================
 * 3. Exact Analytical Backward Scatter Through F2 Pulses -> Byte Poles & Wave Weights
 * ============================================================================ */

/* Scatter pulse gradients back to constituent bytes with exact unit-row Jacobian pullback */
__global__ void scar_f2_pulse_to_byte_bwd_kernel(
    const float* __restrict__ d_hf_bytes,       /* [B * T, d_form] */
    const float* __restrict__ d_hw_bytes,       /* [B * T, d_world] */
    const uint8_t* __restrict__ d_is_break,     /* [B * T] */
    const int32_t* __restrict__ d_byte_to_pulse,/* [B * T] */
    const float* __restrict__ d_grad_pulse_hf,  /* [max_P, d_form] */
    const float* __restrict__ d_grad_pulse_hw,  /* [max_P, d_world] */
    const float* __restrict__ d_grad_hf_direct, /* [B * T, d_form] or NULL */
    const float* __restrict__ d_grad_hw_direct, /* [B * T, d_world] or NULL */
    float* __restrict__ d_byte_ghf_out,         /* [B * T, d_form] */
    float* __restrict__ d_byte_ghw_out,         /* [B * T, d_world] */
    uint32_t B,
    uint32_t T,
    uint32_t d_form,
    uint32_t d_world
) {
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd_red[4];
    __shared__ double sd_red2[4];

    size_t bt_tot = (size_t)B * (size_t)T;
    #pragma unroll 1
    for (size_t bt = (size_t)blockIdx.x; bt < bt_tot; bt += (size_t)gridDim.x) {
        uint32_t b = (uint32_t)(bt / (size_t)T);
        uint32_t t = (uint32_t)(bt - (size_t)b * (size_t)T);
        int32_t p = d_byte_to_pulse[bt];

        /* Find [t_start, t_end] of current pulse in row b for exact decay + 1/||a||_2 unit pullback */
        size_t row_off = (size_t)b * (size_t)T;
        uint32_t t_start = t;
        while (t_start > 0u && d_is_break[row_off + (size_t)t_start] == 0u) {
            --t_start;
        }
        uint32_t t_end = t;
        while (t_end + 1u < T && d_is_break[row_off + (size_t)t_end + 1u] == 0u) {
            ++t_end;
        }
        float w_decay = powf(0.85f, (float)(t_end - t));
        size_t s_idx = row_off + (size_t)t_start;
        size_t e_idx = row_off + (size_t)t_end;

        /* 1. Pulse hf unit-row Jacobian pullback: g_af = (gp_hf - <gp_hf, u_f> u_f) / ||a_f||_2, then * w_decay + gd_hf */
        const float* gp_hf = d_grad_pulse_hf ? (d_grad_pulse_hf + (size_t)p * (size_t)d_form) : nullptr;
        const float* gd_hf = d_grad_hf_direct ? (d_grad_hf_direct + bt * (size_t)d_form) : nullptr;
        float* out_ghf = d_byte_ghf_out + bt * (size_t)d_form;

        double af_sq = 0.0;
        double dot_gf_af = 0.0;
        double r_af[8];
        const bool cache_f = (d_form <= 1024u);
        for (uint32_t k_it = 0u, c = (uint32_t)tid; c < d_form; ++k_it, c += 128u) {
            double af = 0.0;
            float w = 1.0f;
            for (size_t j = e_idx + 1ULL; j > s_idx; --j) {
                af += (double)w * (double)scar_dev_sanitize(d_hf_bytes[(j - 1ULL) * (size_t)d_form + (size_t)c]);
                w *= 0.85f;
            }
            if (cache_f) r_af[k_it] = af;
            float gp = gp_hf ? scar_dev_sanitize(gp_hf[c]) : 0.0f;
            af_sq += af * af;
            dot_gf_af += (double)gp * af;
        }
        af_sq = scar_warp_reduce_sum_f64(af_sq);
        dot_gf_af = scar_warp_reduce_sum_f64(dot_gf_af);
        if (lane == 0) { sd_red[warp] = af_sq; sd_red2[warp] = dot_gf_af; }
        __syncthreads();
        if (tid == 0) {
            sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
            sd_red2[0] = sd_red2[0] + sd_red2[1] + sd_red2[2] + sd_red2[3];
        }
        __syncthreads();
        double af_sq_tot = sd_red[0];
        double inv_af = (af_sq_tot > 1e-300) ? (1.0 / sqrt(af_sq_tot)) : 0.0;
        double coef_af = (af_sq_tot > 1e-300) ? (sd_red2[0] / af_sq_tot) : 0.0;

        for (uint32_t k_it = 0u, c = (uint32_t)tid; c < d_form; ++k_it, c += 128u) {
            double af = 0.0;
            if (cache_f) {
                af = r_af[k_it];
            } else {
                float w = 1.0f;
                for (size_t j = e_idx + 1ULL; j > s_idx; --j) {
                    af += (double)w * (double)scar_dev_sanitize(d_hf_bytes[(j - 1ULL) * (size_t)d_form + (size_t)c]);
                    w *= 0.85f;
                }
            }
            double gp_v = gp_hf ? (double)scar_dev_sanitize(gp_hf[c]) : 0.0;
            double g_af = (gp_v - coef_af * af) * inv_af;
            double g_dir = gd_hf ? (double)scar_dev_sanitize(gd_hf[c]) : 0.0;
            out_ghf[c] = scar_dev_clamp_f64_to_f32((double)w_decay * g_af + g_dir);
        }
        __syncthreads();

        /* 2. Pulse hw unit-row Jacobian pullback: g_aw = (gp_hw - <gp_hw, u_w> u_w) / ||a_w||_2, then * w_decay + gd_hw */
        const float* gp_hw = d_grad_pulse_hw ? (d_grad_pulse_hw + (size_t)p * (size_t)d_world) : nullptr;
        const float* gd_hw = d_grad_hw_direct ? (d_grad_hw_direct + bt * (size_t)d_world) : nullptr;
        float* out_ghw = d_byte_ghw_out + bt * (size_t)d_world;

        double aw_sq = 0.0;
        double dot_gw_aw = 0.0;
        double r_aw[8];
        const bool cache_w = (d_world <= 1024u);
        for (uint32_t k_it = 0u, c = (uint32_t)tid; c < d_world; ++k_it, c += 128u) {
            double aw = 0.0;
            float w = 1.0f;
            for (size_t j = e_idx + 1ULL; j > s_idx; --j) {
                aw += (double)w * (double)scar_dev_sanitize(d_hw_bytes[(j - 1ULL) * (size_t)d_world + (size_t)c]);
                w *= 0.85f;
            }
            if (cache_w) r_aw[k_it] = aw;
            float gp = gp_hw ? scar_dev_sanitize(gp_hw[c]) : 0.0f;
            aw_sq += aw * aw;
            dot_gw_aw += (double)gp * aw;
        }
        aw_sq = scar_warp_reduce_sum_f64(aw_sq);
        dot_gw_aw = scar_warp_reduce_sum_f64(dot_gw_aw);
        if (lane == 0) { sd_red[warp] = aw_sq; sd_red2[warp] = dot_gw_aw; }
        __syncthreads();
        if (tid == 0) {
            sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
            sd_red2[0] = sd_red2[0] + sd_red2[1] + sd_red2[2] + sd_red2[3];
        }
        __syncthreads();
        double aw_sq_tot = sd_red[0];
        double inv_aw = (aw_sq_tot > 1e-300) ? (1.0 / sqrt(aw_sq_tot)) : 0.0;
        double coef_aw = (aw_sq_tot > 1e-300) ? (sd_red2[0] / aw_sq_tot) : 0.0;

        for (uint32_t k_it = 0u, c = (uint32_t)tid; c < d_world; ++k_it, c += 128u) {
            double aw = 0.0;
            if (cache_w) {
                aw = r_aw[k_it];
            } else {
                float w = 1.0f;
                for (size_t j = e_idx + 1ULL; j > s_idx; --j) {
                    aw += (double)w * (double)scar_dev_sanitize(d_hw_bytes[(j - 1ULL) * (size_t)d_world + (size_t)c]);
                    w *= 0.85f;
                }
            }
            double gp_v = gp_hw ? (double)scar_dev_sanitize(gp_hw[c]) : 0.0;
            double g_aw = (gp_v - coef_aw * aw) * inv_aw;
            double g_dir = gd_hw ? (double)scar_dev_sanitize(gd_hw[c]) : 0.0;
            out_ghw[c] = scar_dev_clamp_f64_to_f32((double)w_decay * g_aw + g_dir);
        }
        __syncthreads();
    }
}

/* Scatter byte stem gradients through exact unit-row Jacobians (hf, hw_tot, hw0, 0.28*ms_u) -> byte poles, ngram_w.
 * M5.3: Register-caches acc_f/acc_w/ms_w when df,dw <= 1024 (4x fewer 19-tap random gathers!), and when
 * d_byte_gms_out != nullptr writes (gf, gw, g_ms) in-place into (d_byte_ghf, d_byte_ghw, d_byte_gms_out)
 * for zero-SMEM-atomic Block-64 bijective pole reduction! */
__global__ void scar_f2_byte_to_poles_bwd_kernel(
    const uint8_t* __restrict__ d_batch_bytes,      /* [B, T] */
    const uint8_t* __restrict__ d_prev_recent_bytes,/* [B, 64] */
    const uint32_t* __restrict__ d_prev_recent_len, /* [B] */
    const float* __restrict__ d_form_poles,         /* [V, d_form] */
    const float* __restrict__ d_world_poles,        /* [V, d_world] */
    const float* __restrict__ d_head_scalars,       /* [16] */
    float* __restrict__ d_byte_ghf,                 /* [B * T, d_form] (overwritten with gf if d_byte_gms_out != NULL) */
    float* __restrict__ d_byte_ghw,                 /* [B * T, d_world] (overwritten with gw if d_byte_gms_out != NULL) */
    float* __restrict__ d_grad_form_poles,          /* [V, d_form] (used when d_byte_gms_out == NULL) */
    float* __restrict__ d_grad_world_poles,         /* [V, d_world] (used when d_byte_gms_out == NULL) */
    float* __restrict__ d_grad_ngram_w,             /* [7] or NULL */
    float* __restrict__ d_byte_gms_out,             /* [B * T, d_world] or NULL (enables 2-pass SMEM reduce!) */
    uint32_t B,
    uint32_t T,
    uint32_t d_form,
    uint32_t d_world,
    uint32_t V
) {
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd_red[4];
    __shared__ double sd_red2[4];

    const int k_lags[6] = {1, 2, 3, 5, 8, 13};
    const float k_def_nw[7] = {0.40f, 0.20f, 0.13f, 0.10f, 0.07f, 0.06f, 0.04f};
    float nw[7];
    #pragma unroll
    for (int i = 0; i < 7; ++i) {
        nw[i] = d_head_scalars ? scar_dev_sanitize(d_head_scalars[6 + i]) : k_def_nw[i];
    }

    const int defer_pole_scatter = (d_byte_gms_out != nullptr) ? 1 : 0;
    const bool cache_f = (d_form <= 1024u);
    const bool cache_w = (d_world <= 1024u);

    int v_mod = (int)((V >= 2u) ? V : 256u);
    size_t bt_tot = (size_t)B * (size_t)T;
    #pragma unroll 1
    for (size_t bt = (size_t)blockIdx.x; bt < bt_tot; bt += (size_t)gridDim.x) {
        uint32_t b = (uint32_t)(bt / (size_t)T);
        uint32_t t = (uint32_t)(bt - (size_t)b * (size_t)T);

        const uint8_t* row_b = d_batch_bytes + (size_t)b * (size_t)T;
        const uint8_t* row_r = d_prev_recent_bytes ? (d_prev_recent_bytes + (size_t)b * 64ULL) : nullptr;
        int r_len = d_prev_recent_len ? (int)(d_prev_recent_len[b] <= 64u ? d_prev_recent_len[b] : 64u) : 0;

        int raw_id0 = (int)row_b[t];
        int id_m1 = scar_dev_fetch_causal_byte(row_b, row_r, r_len, (int)t - 1);
        int id_m2 = scar_dev_fetch_causal_byte(row_b, row_r, r_len, (int)t - 2);
        int id_m3 = scar_dev_fetch_causal_byte(row_b, row_r, r_len, (int)t - 3);
        bool rep1 = (id_m1 >= 0) && (raw_id0 == id_m1);
        bool rep2 = rep1 && (id_m2 >= 0) && (id_m1 == id_m2);
        bool rep3 = rep2 && (id_m3 >= 0) && (id_m2 == id_m3);

        int id0 = raw_id0 % v_mod;
        int lag_ids[6];
        #pragma unroll
        for (int l = 0; l < 6; ++l) {
            int raw_lag = scar_dev_fetch_causal_byte(row_b, row_r, r_len, (int)t - k_lags[l]);
            lag_ids[l] = (raw_lag >= 0) ? (raw_lag % v_mod) : -1;
        }

        int span_ids[12];
        int span_len = 1;
        span_ids[0] = id0;
        for (int s = 1; s < 12; ++s) {
            int pid = scar_dev_fetch_causal_byte(row_b, row_r, r_len, (int)t - s);
            if (pid < 0 || scar_dev_is_delimiter_byte((uint8_t)pid)) break;
            span_ids[s] = pid % v_mod;
            span_len = s + 1;
        }

        float* ghf = d_byte_ghf + bt * (size_t)d_form;
        float* ghw = d_byte_ghw + bt * (size_t)d_world;
        float* gms_dst = defer_pole_scatter ? (d_byte_gms_out + bt * (size_t)d_world) : nullptr;
        double dnw_loc[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double pole_atomic_cap = 0.02 * (double)FLT_MAX / (double)((bt_tot > 0ULL) ? bt_tot : 1ULL);
        double nw_atomic_cap   = 0.05 * (double)FLT_MAX / (double)((bt_tot > 0ULL) ? (bt_tot * 4ULL) : 4ULL);

        /* --- Part 1: Form stem exact unit-row Jacobian (inv_hf) --- */
        int df = (int)d_form;
        double r_acc_f[8];
        double hf_sq = 0.0;
        double dot_ghf_acc = 0.0;
        for (int k_it = 0, c = tid; c < df; ++k_it, c += 128) {
            double acc = (double)nw[0] * (double)scar_dev_sanitize(d_form_poles[(size_t)id0 * (size_t)df + (size_t)c]);
            #pragma unroll
            for (int l = 0; l < 6; ++l) {
                int lid = lag_ids[l];
                if (lid >= 0) {
                    int sc = scar_dev_rolled64_col(c, (l + 1) * 7);
                    acc += (double)nw[l + 1] * (double)scar_dev_sanitize(d_form_poles[(size_t)lid * (size_t)df + (size_t)sc]);
                }
            }
            if (rep1) acc += 0.42 * (double)scar_dev_sanitize(d_form_poles[(size_t)id0 * (size_t)df + (size_t)scar_dev_rolled64_col(c, 5)]);
            if (rep2) acc += 0.38 * (double)scar_dev_sanitize(d_form_poles[(size_t)id0 * (size_t)df + (size_t)scar_dev_rolled64_col(c, 13)]);
            if (rep3) acc += 0.34 * (double)scar_dev_sanitize(d_form_poles[(size_t)id0 * (size_t)df + (size_t)scar_dev_rolled64_col(c, 21)]);
            if (cache_f) r_acc_f[k_it] = acc;
            hf_sq += acc * acc;
            dot_ghf_acc += (double)scar_dev_sanitize(ghf[c]) * acc;
        }
        hf_sq = scar_warp_reduce_sum_f64(hf_sq);
        dot_ghf_acc = scar_warp_reduce_sum_f64(dot_ghf_acc);
        if (lane == 0) { sd_red[warp] = hf_sq; sd_red2[warp] = dot_ghf_acc; }
        __syncthreads();
        if (tid == 0) {
            sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
            sd_red2[0] = sd_red2[0] + sd_red2[1] + sd_red2[2] + sd_red2[3];
        }
        __syncthreads();
        double hf_sq_tot = sd_red[0];
        double inv_hf = (hf_sq_tot > 1e-300) ? (1.0 / sqrt(hf_sq_tot)) : 0.0;
        double coef_hf = (hf_sq_tot > 1e-300) ? (sd_red2[0] / hf_sq_tot) : 0.0;

        for (int k_it = 0, c = tid; c < df; ++k_it, c += 128) {
            double acc = 0.0;
            if (cache_f) {
                acc = r_acc_f[k_it];
            } else {
                acc = (double)nw[0] * (double)scar_dev_sanitize(d_form_poles[(size_t)id0 * (size_t)df + (size_t)c]);
                #pragma unroll
                for (int l = 0; l < 6; ++l) {
                    int lid = lag_ids[l];
                    if (lid >= 0) {
                        int sc = scar_dev_rolled64_col(c, (l + 1) * 7);
                        acc += (double)nw[l + 1] * (double)scar_dev_sanitize(d_form_poles[(size_t)lid * (size_t)df + (size_t)sc]);
                    }
                }
                if (rep1) acc += 0.42 * (double)scar_dev_sanitize(d_form_poles[(size_t)id0 * (size_t)df + (size_t)scar_dev_rolled64_col(c, 5)]);
                if (rep2) acc += 0.38 * (double)scar_dev_sanitize(d_form_poles[(size_t)id0 * (size_t)df + (size_t)scar_dev_rolled64_col(c, 13)]);
                if (rep3) acc += 0.34 * (double)scar_dev_sanitize(d_form_poles[(size_t)id0 * (size_t)df + (size_t)scar_dev_rolled64_col(c, 21)]);
            }

            double gf_d = fmin(fmax(((double)scar_dev_sanitize(ghf[c]) - coef_hf * acc) * inv_hf, -pole_atomic_cap), pole_atomic_cap);
            float gf = scar_dev_clamp_f64_to_f32(gf_d);
            bool gf_nz = (fabs(gf_d) > 1e-18);
            if (defer_pole_scatter) {
                ghf[c] = gf_nz ? gf : 0.0f;
            }
            if (gf_nz) {
                if (!defer_pole_scatter && d_grad_form_poles != nullptr) {
                    atomicAdd(&d_grad_form_poles[(size_t)id0 * (size_t)df + (size_t)c],
                              scar_dev_clamp_f64_to_f32(fmin(fmax((double)nw[0] * gf_d, -pole_atomic_cap), pole_atomic_cap)));
                }
                if (d_grad_ngram_w) {
                    dnw_loc[0] += gf_d * (double)scar_dev_sanitize(d_form_poles[(size_t)id0 * (size_t)df + (size_t)c]);
                }
                #pragma unroll
                for (int l = 0; l < 6; ++l) {
                    int lid = lag_ids[l];
                    if (lid >= 0) {
                        int sc = scar_dev_rolled64_col(c, (l + 1) * 7);
                        if (!defer_pole_scatter && d_grad_form_poles != nullptr) {
                            atomicAdd(&d_grad_form_poles[(size_t)lid * (size_t)df + (size_t)sc],
                                      scar_dev_clamp_f64_to_f32(fmin(fmax((double)nw[l + 1] * gf_d, -pole_atomic_cap), pole_atomic_cap)));
                        }
                        if (d_grad_ngram_w) {
                            dnw_loc[l + 1] += gf_d * (double)scar_dev_sanitize(d_form_poles[(size_t)lid * (size_t)df + (size_t)sc]);
                        }
                    }
                }
                if (!defer_pole_scatter && d_grad_form_poles != nullptr) {
                    if (rep1) atomicAdd(&d_grad_form_poles[(size_t)id0 * (size_t)df + (size_t)scar_dev_rolled64_col(c, 5)], 0.42f * gf);
                    if (rep2) atomicAdd(&d_grad_form_poles[(size_t)id0 * (size_t)df + (size_t)scar_dev_rolled64_col(c, 13)], 0.38f * gf);
                    if (rep3) atomicAdd(&d_grad_form_poles[(size_t)id0 * (size_t)df + (size_t)scar_dev_rolled64_col(c, 21)], 0.34f * gf);
                }
            }
        }
        __syncthreads();

        /* --- Part 2: World stem exact chain of unit-row Jacobians (inv_hwt, inv_hw0, 0.28 * inv_ms_u) --- */
        int dw = (int)d_world;
        double r_acc_w[8];
        double r_ms_w[8];
        /* Pass 2.1: acc_w^2 and ms^2 (cached in registers when dw <= 1024 -> eliminates 3/4 of 19-tap gathers!) */
        double hw0_sq = 0.0;
        double ms_sq = 0.0;
        for (int k_it = 0, c = tid; c < dw; ++k_it, c += 128) {
            double acc = (double)nw[0] * (double)scar_dev_sanitize(d_world_poles[(size_t)id0 * (size_t)dw + (size_t)c]);
            #pragma unroll
            for (int l = 0; l < 6; ++l) {
                int lid = lag_ids[l];
                if (lid >= 0) {
                    int sc = scar_dev_rolled64_col(c, (l + 1) * 7);
                    acc += (double)nw[l + 1] * (double)scar_dev_sanitize(d_world_poles[(size_t)lid * (size_t)dw + (size_t)sc]);
                }
            }
            if (rep1) acc += 0.42 * (double)scar_dev_sanitize(d_world_poles[(size_t)id0 * (size_t)dw + (size_t)scar_dev_rolled64_col(c, 5)]);
            if (rep2) acc += 0.38 * (double)scar_dev_sanitize(d_world_poles[(size_t)id0 * (size_t)dw + (size_t)scar_dev_rolled64_col(c, 13)]);
            if (rep3) acc += 0.34 * (double)scar_dev_sanitize(d_world_poles[(size_t)id0 * (size_t)dw + (size_t)scar_dev_rolled64_col(c, 21)]);

            double ms = 0.0;
            float dec = 1.0f;
            for (int s = 0; s < span_len; ++s) {
                int sc = scar_dev_rolled64_col(c, s * 3);
                ms += (double)dec * (double)scar_dev_sanitize(d_world_poles[(size_t)span_ids[s] * (size_t)dw + (size_t)sc]);
                dec *= 0.88f;
            }
            if (cache_w) {
                r_acc_w[k_it] = acc;
                r_ms_w[k_it]  = ms;
            }
            hw0_sq += acc * acc;
            ms_sq += ms * ms;
        }
        hw0_sq = scar_warp_reduce_sum_f64(hw0_sq);
        ms_sq = scar_warp_reduce_sum_f64(ms_sq);
        if (lane == 0) { sd_red[warp] = hw0_sq; sd_red2[warp] = ms_sq; }
        __syncthreads();
        if (tid == 0) {
            sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
            sd_red2[0] = sd_red2[0] + sd_red2[1] + sd_red2[2] + sd_red2[3];
        }
        __syncthreads();
        double hw0_sq_tot = sd_red[0];
        double ms_sq_tot  = sd_red2[0];
        double inv_hw0  = (hw0_sq_tot > 1e-300) ? (1.0 / sqrt(hw0_sq_tot)) : 0.0;
        double inv_ms_u = (ms_sq_tot > 1e-300)  ? (1.0 / sqrt(ms_sq_tot))  : 0.0;
        __syncthreads();

        /* Pass 2.2: comb^2 and <ghw, comb> */
        double comb_sq = 0.0;
        double dot_ghw_comb = 0.0;
        for (int k_it = 0, c = tid; c < dw; ++k_it, c += 128) {
            double acc = 0.0;
            double ms  = 0.0;
            if (cache_w) {
                acc = r_acc_w[k_it];
                ms  = (inv_ms_u > 0.0) ? r_ms_w[k_it] : 0.0;
            } else {
                acc = (double)nw[0] * (double)scar_dev_sanitize(d_world_poles[(size_t)id0 * (size_t)dw + (size_t)c]);
                #pragma unroll
                for (int l = 0; l < 6; ++l) {
                    int lid = lag_ids[l];
                    if (lid >= 0) {
                        int sc = scar_dev_rolled64_col(c, (l + 1) * 7);
                        acc += (double)nw[l + 1] * (double)scar_dev_sanitize(d_world_poles[(size_t)lid * (size_t)dw + (size_t)sc]);
                    }
                }
                if (rep1) acc += 0.42 * (double)scar_dev_sanitize(d_world_poles[(size_t)id0 * (size_t)dw + (size_t)scar_dev_rolled64_col(c, 5)]);
                if (rep2) acc += 0.38 * (double)scar_dev_sanitize(d_world_poles[(size_t)id0 * (size_t)dw + (size_t)scar_dev_rolled64_col(c, 13)]);
                if (rep3) acc += 0.34 * (double)scar_dev_sanitize(d_world_poles[(size_t)id0 * (size_t)dw + (size_t)scar_dev_rolled64_col(c, 21)]);
                if (inv_ms_u > 0.0) {
                    float dec = 1.0f;
                    for (int s = 0; s < span_len; ++s) {
                        int sc = scar_dev_rolled64_col(c, s * 3);
                        ms += (double)dec * (double)scar_dev_sanitize(d_world_poles[(size_t)span_ids[s] * (size_t)dw + (size_t)sc]);
                        dec *= 0.88f;
                    }
                }
            }
            double comb = acc * inv_hw0 + 0.28 * (ms * inv_ms_u);
            comb_sq += comb * comb;
            dot_ghw_comb += (double)scar_dev_sanitize(ghw[c]) * comb;
        }
        comb_sq = scar_warp_reduce_sum_f64(comb_sq);
        dot_ghw_comb = scar_warp_reduce_sum_f64(dot_ghw_comb);
        if (lane == 0) { sd_red[warp] = comb_sq; sd_red2[warp] = dot_ghw_comb; }
        __syncthreads();
        if (tid == 0) {
            sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
            sd_red2[0] = sd_red2[0] + sd_red2[1] + sd_red2[2] + sd_red2[3];
        }
        __syncthreads();
        double comb_sq_tot = sd_red[0];
        double inv_hwt  = (comb_sq_tot > 1e-300) ? (1.0 / sqrt(comb_sq_tot)) : 0.0;
        double coef_hwt = (comb_sq_tot > 1e-300) ? (sd_red2[0] / comb_sq_tot) : 0.0;
        __syncthreads();

        /* Pass 2.3: <g_comb, hw_0> and <g_comb, ms_u> */
        double dot_gc_hw0 = 0.0;
        double dot_gc_msu = 0.0;
        for (int k_it = 0, c = tid; c < dw; ++k_it, c += 128) {
            double acc = 0.0;
            double ms  = 0.0;
            if (cache_w) {
                acc = r_acc_w[k_it];
                ms  = (inv_ms_u > 0.0) ? r_ms_w[k_it] : 0.0;
            } else {
                acc = (double)nw[0] * (double)scar_dev_sanitize(d_world_poles[(size_t)id0 * (size_t)dw + (size_t)c]);
                #pragma unroll
                for (int l = 0; l < 6; ++l) {
                    int lid = lag_ids[l];
                    if (lid >= 0) {
                        int sc = scar_dev_rolled64_col(c, (l + 1) * 7);
                        acc += (double)nw[l + 1] * (double)scar_dev_sanitize(d_world_poles[(size_t)lid * (size_t)dw + (size_t)sc]);
                    }
                }
                if (rep1) acc += 0.42 * (double)scar_dev_sanitize(d_world_poles[(size_t)id0 * (size_t)dw + (size_t)scar_dev_rolled64_col(c, 5)]);
                if (rep2) acc += 0.38 * (double)scar_dev_sanitize(d_world_poles[(size_t)id0 * (size_t)dw + (size_t)scar_dev_rolled64_col(c, 13)]);
                if (rep3) acc += 0.34 * (double)scar_dev_sanitize(d_world_poles[(size_t)id0 * (size_t)dw + (size_t)scar_dev_rolled64_col(c, 21)]);
                if (inv_ms_u > 0.0) {
                    float dec = 1.0f;
                    for (int s = 0; s < span_len; ++s) {
                        int sc = scar_dev_rolled64_col(c, s * 3);
                        ms += (double)dec * (double)scar_dev_sanitize(d_world_poles[(size_t)span_ids[s] * (size_t)dw + (size_t)sc]);
                        dec *= 0.88f;
                    }
                }
            }
            double hw0 = acc * inv_hw0;
            double msu = ms * inv_ms_u;
            double comb = hw0 + 0.28 * msu;
            double g_comb = ((double)scar_dev_sanitize(ghw[c]) - coef_hwt * comb) * inv_hwt;
            dot_gc_hw0 += g_comb * hw0;
            dot_gc_msu += g_comb * msu;
        }
        dot_gc_hw0 = scar_warp_reduce_sum_f64(dot_gc_hw0);
        dot_gc_msu = scar_warp_reduce_sum_f64(dot_gc_msu);
        if (lane == 0) { sd_red[warp] = dot_gc_hw0; sd_red2[warp] = dot_gc_msu; }
        __syncthreads();
        if (tid == 0) {
            sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
            sd_red2[0] = sd_red2[0] + sd_red2[1] + sd_red2[2] + sd_red2[3];
        }
        __syncthreads();
        double f_dot_gc_hw0 = sd_red[0];
        double f_dot_gc_msu = sd_red2[0];

        /* Pass 2.4: Exact g_acc_w and g_ms -> byte_world_poles (or deferred SMEM reduce) + dnw_loc */
        for (int k_it = 0, c = tid; c < dw; ++k_it, c += 128) {
            double acc = 0.0;
            double ms  = 0.0;
            if (cache_w) {
                acc = r_acc_w[k_it];
                ms  = (inv_ms_u > 0.0) ? r_ms_w[k_it] : 0.0;
            } else {
                acc = (double)nw[0] * (double)scar_dev_sanitize(d_world_poles[(size_t)id0 * (size_t)dw + (size_t)c]);
                #pragma unroll
                for (int l = 0; l < 6; ++l) {
                    int lid = lag_ids[l];
                    if (lid >= 0) {
                        int sc = scar_dev_rolled64_col(c, (l + 1) * 7);
                        acc += (double)nw[l + 1] * (double)scar_dev_sanitize(d_world_poles[(size_t)lid * (size_t)dw + (size_t)sc]);
                    }
                }
                if (rep1) acc += 0.42 * (double)scar_dev_sanitize(d_world_poles[(size_t)id0 * (size_t)dw + (size_t)scar_dev_rolled64_col(c, 5)]);
                if (rep2) acc += 0.38 * (double)scar_dev_sanitize(d_world_poles[(size_t)id0 * (size_t)dw + (size_t)scar_dev_rolled64_col(c, 13)]);
                if (rep3) acc += 0.34 * (double)scar_dev_sanitize(d_world_poles[(size_t)id0 * (size_t)dw + (size_t)scar_dev_rolled64_col(c, 21)]);
                if (inv_ms_u > 0.0) {
                    float dec = 1.0f;
                    for (int s = 0; s < span_len; ++s) {
                        int sc = scar_dev_rolled64_col(c, s * 3);
                        ms += (double)dec * (double)scar_dev_sanitize(d_world_poles[(size_t)span_ids[s] * (size_t)dw + (size_t)sc]);
                        dec *= 0.88f;
                    }
                }
            }
            double hw0 = acc * inv_hw0;
            double msu = ms * inv_ms_u;
            double comb = hw0 + 0.28 * msu;
            double g_comb = ((double)scar_dev_sanitize(ghw[c]) - coef_hwt * comb) * inv_hwt;

            double gw_d   = fmin(fmax((g_comb - f_dot_gc_hw0 * hw0) * inv_hw0, -pole_atomic_cap), pole_atomic_cap);
            double g_ms_d = (inv_ms_u > 0.0) ? fmin(fmax(0.28 * (g_comb - f_dot_gc_msu * msu) * inv_ms_u, -pole_atomic_cap), pole_atomic_cap) : 0.0;
            float gw   = scar_dev_clamp_f64_to_f32(gw_d);
            float g_ms = scar_dev_clamp_f64_to_f32(g_ms_d);
            bool gw_nz  = (fabs(gw_d) > 1e-18);
            bool gms_nz = (fabsf(g_ms) > 1e-18f);

            if (defer_pole_scatter) {
                ghw[c]     = gw_nz  ? gw   : 0.0f;
                gms_dst[c] = gms_nz ? g_ms : 0.0f;
            }
            if (gw_nz) {
                if (!defer_pole_scatter && d_grad_world_poles != nullptr) {
                    atomicAdd(&d_grad_world_poles[(size_t)id0 * (size_t)dw + (size_t)c],
                              scar_dev_clamp_f64_to_f32(fmin(fmax((double)nw[0] * gw_d, -pole_atomic_cap), pole_atomic_cap)));
                }
                if (d_grad_ngram_w) {
                    dnw_loc[0] += gw_d * (double)scar_dev_sanitize(d_world_poles[(size_t)id0 * (size_t)dw + (size_t)c]);
                }
                #pragma unroll
                for (int l = 0; l < 6; ++l) {
                    int lid = lag_ids[l];
                    if (lid >= 0) {
                        int sc = scar_dev_rolled64_col(c, (l + 1) * 7);
                        if (!defer_pole_scatter && d_grad_world_poles != nullptr) {
                            atomicAdd(&d_grad_world_poles[(size_t)lid * (size_t)dw + (size_t)sc],
                                      scar_dev_clamp_f64_to_f32(fmin(fmax((double)nw[l + 1] * gw_d, -pole_atomic_cap), pole_atomic_cap)));
                        }
                        if (d_grad_ngram_w) {
                            dnw_loc[l + 1] += gw_d * (double)scar_dev_sanitize(d_world_poles[(size_t)lid * (size_t)dw + (size_t)sc]);
                        }
                    }
                }
                if (!defer_pole_scatter && d_grad_world_poles != nullptr) {
                    if (rep1) atomicAdd(&d_grad_world_poles[(size_t)id0 * (size_t)dw + (size_t)scar_dev_rolled64_col(c, 5)], 0.42f * gw);
                    if (rep2) atomicAdd(&d_grad_world_poles[(size_t)id0 * (size_t)dw + (size_t)scar_dev_rolled64_col(c, 13)], 0.38f * gw);
                    if (rep3) atomicAdd(&d_grad_world_poles[(size_t)id0 * (size_t)dw + (size_t)scar_dev_rolled64_col(c, 21)], 0.34f * gw);
                }
            }
            if (!defer_pole_scatter && d_grad_world_poles != nullptr && gms_nz) {
                float dec = 1.0f;
                for (int s = 0; s < span_len; ++s) {
                    int sc = scar_dev_rolled64_col(c, s * 3);
                    atomicAdd(&d_grad_world_poles[(size_t)span_ids[s] * (size_t)dw + (size_t)sc], dec * g_ms);
                    dec *= 0.88f;
                }
            }
        }

        if (d_grad_ngram_w) {
            #pragma unroll
            for (int i = 0; i < 7; ++i) {
                double s_d = scar_warp_reduce_sum_f64(dnw_loc[i]);
                float s = scar_dev_sanitize((float)fmin(fmax(s_d, -nw_atomic_cap), nw_atomic_cap));
                if (lane == 0 && fabsf(s) > 1e-18f) {
                    atomicAdd(&d_grad_ngram_w[i], s);
                }
            }
        }
        __syncthreads();
    }
}

/* M5.3 Bijective Block-64 SMEM-Privatized Pole Pullback Reduction (0 SMEM atomics, 33.0 KiB total SMEM < 48 KiB!):
 *   Pull duality: dst_col = (src_col - sh) & 63  <=>  src_col = (dst_col + (sh & 63)) & 63.
 *   Thread tid in 0..63 exclusively owns s_gpole[0..127][tid] (zero bank conflicts, zero inter-warp races!),
 *   supporting arbitrary V >= 2 (256, 259, ...) via 128-row tiles in blockIdx.y! */
__global__ void scar_f2_poles_smem_reduce_bwd_kernel(
    const uint8_t* __restrict__ d_batch_bytes,      /* [B, T] */
    const uint8_t* __restrict__ d_prev_recent_bytes,/* [B, 64] */
    const uint32_t* __restrict__ d_prev_recent_len, /* [B] */
    const float* __restrict__ d_head_scalars,       /* [16] */
    const float* __restrict__ d_byte_g1,            /* [B * T, D] (gf for Form, gw for World) */
    const float* __restrict__ d_byte_g2,            /* [B * T, D] (NULL for Form, g_ms for World) */
    float* __restrict__ d_grad_poles,               /* [V, D] */
    uint32_t B,
    uint32_t T,
    uint32_t D,
    uint32_t V
) {
    uint32_t b64 = blockIdx.x;
    uint32_t v_base = blockIdx.y * 128u;
    if ((b64 << 6) >= D || v_base >= V) return;
    uint32_t v_lim = (v_base + 128u <= V) ? 128u : (V - v_base);

    size_t bt_tot = (size_t)B * (size_t)T;
    size_t n_chunks = (size_t)gridDim.z;
    size_t chunk_sz = (bt_tot + n_chunks - 1ULL) / n_chunks;
    size_t bt_start = (size_t)blockIdx.z * chunk_sz;
    if (bt_start >= bt_tot) return;
    size_t bt_end = bt_start + chunk_sz;
    if (bt_end > bt_tot) bt_end = bt_tot;

    int tid = (int)threadIdx.x; /* 64 threads */
    __shared__ float s_gpole[128][65];
    __shared__ float s_g1[64];
    __shared__ float s_g2[64];

    for (uint32_t rv = 0u; rv < v_lim; ++rv) {
        s_gpole[rv][tid] = 0.0f;
    }

    const int k_lags[6] = {1, 2, 3, 5, 8, 13};
    const float k_def_nw[7] = {0.40f, 0.20f, 0.13f, 0.10f, 0.07f, 0.06f, 0.04f};
    float nw[7];
    #pragma unroll
    for (int i = 0; i < 7; ++i) {
        nw[i] = d_head_scalars ? scar_dev_sanitize(d_head_scalars[6 + i]) : k_def_nw[i];
    }

    const int is_world = (d_byte_g2 != nullptr) ? 1 : 0;
    const int v_mod = (int)((V >= 2u) ? V : 256u);
    const double pole_atomic_cap = 0.02 * (double)FLT_MAX / (double)((bt_tot > 0ULL) ? bt_tot : 1ULL);
    const size_t col = ((size_t)b64 << 6) + (size_t)tid;

    #pragma unroll 1
    for (size_t bt = bt_start; bt < bt_end; ++bt) {
        uint32_t b = (uint32_t)(bt / (size_t)T);
        uint32_t t = (uint32_t)(bt - (size_t)b * (size_t)T);

        const uint8_t* row_b = d_batch_bytes + (size_t)b * (size_t)T;
        const uint8_t* row_r = d_prev_recent_bytes ? (d_prev_recent_bytes + (size_t)b * 64ULL) : nullptr;
        int r_len = d_prev_recent_len ? (int)(d_prev_recent_len[b] <= 64u ? d_prev_recent_len[b] : 64u) : 0;

        int raw_id0 = (int)row_b[t];
        int id_m1 = scar_dev_fetch_causal_byte(row_b, row_r, r_len, (int)t - 1);
        int id_m2 = scar_dev_fetch_causal_byte(row_b, row_r, r_len, (int)t - 2);
        int id_m3 = scar_dev_fetch_causal_byte(row_b, row_r, r_len, (int)t - 3);
        bool rep1 = (id_m1 >= 0) && (raw_id0 == id_m1);
        bool rep2 = rep1 && (id_m2 >= 0) && (id_m1 == id_m2);
        bool rep3 = rep2 && (id_m3 >= 0) && (id_m2 == id_m3);

        int id0 = raw_id0 % v_mod;
        bool any_hit = ((uint32_t)id0 >= v_base && (uint32_t)id0 < v_base + v_lim);

        int lag_ids[6];
        #pragma unroll
        for (int l = 0; l < 6; ++l) {
            int raw_lag = scar_dev_fetch_causal_byte(row_b, row_r, r_len, (int)t - k_lags[l]);
            int lid = (raw_lag >= 0) ? (raw_lag % v_mod) : -1;
            lag_ids[l] = lid;
            if (lid >= 0 && (uint32_t)lid >= v_base && (uint32_t)lid < v_base + v_lim) {
                any_hit = true;
            }
        }

        int span_ids[12];
        int span_len = 1;
        if (is_world) {
            span_ids[0] = id0;
            for (int s = 1; s < 12; ++s) {
                int pid = scar_dev_fetch_causal_byte(row_b, row_r, r_len, (int)t - s);
                if (pid < 0 || scar_dev_is_delimiter_byte((uint8_t)pid)) break;
                int sid = pid % v_mod;
                span_ids[s] = sid;
                span_len = s + 1;
                if ((uint32_t)sid >= v_base && (uint32_t)sid < v_base + v_lim) {
                    any_hit = true;
                }
            }
        }

        if (!any_hit) continue;

        s_g1[tid] = d_byte_g1[bt * (size_t)D + col];
        if (is_world) {
            s_g2[tid] = d_byte_g2[bt * (size_t)D + col];
        }
        __syncthreads();

        if ((uint32_t)id0 >= v_base && (uint32_t)id0 < v_base + v_lim) {
            uint32_t r0 = (uint32_t)id0 - v_base;
            float acc_r = s_gpole[r0][tid];
            float g0 = s_g1[tid];
            if (g0 != 0.0f) {
                acc_r += scar_dev_clamp_f64_to_f32(fmin(fmax((double)nw[0] * (double)g0, -pole_atomic_cap), pole_atomic_cap));
            }
            if (rep1) {
                float gr1 = s_g1[(tid + 5) & 63];
                if (gr1 != 0.0f) acc_r += 0.42f * gr1;
            }
            if (rep2) {
                float gr2 = s_g1[(tid + 13) & 63];
                if (gr2 != 0.0f) acc_r += 0.38f * gr2;
            }
            if (rep3) {
                float gr3 = s_g1[(tid + 21) & 63];
                if (gr3 != 0.0f) acc_r += 0.34f * gr3;
            }
            s_gpole[r0][tid] = acc_r;
        }

        #pragma unroll
        for (int l = 0; l < 6; ++l) {
            int lid = lag_ids[l];
            if (lid >= 0 && (uint32_t)lid >= v_base && (uint32_t)lid < v_base + v_lim) {
                int sh = (l + 1) * 7;
                float gl = s_g1[(tid + (sh & 63)) & 63];
                if (gl != 0.0f) {
                    s_gpole[(uint32_t)lid - v_base][tid] +=
                        scar_dev_clamp_f64_to_f32(fmin(fmax((double)nw[l + 1] * (double)gl, -pole_atomic_cap), pole_atomic_cap));
                }
            }
        }

        if (is_world) {
            float dec = 1.0f;
            for (int s = 0; s < span_len; ++s) {
                int sid = span_ids[s];
                if ((uint32_t)sid >= v_base && (uint32_t)sid < v_base + v_lim) {
                    int sh = s * 3;
                    float gs = s_g2[(tid + (sh & 63)) & 63];
                    if (gs != 0.0f) {
                        s_gpole[(uint32_t)sid - v_base][tid] += dec * gs;
                    }
                }
                dec *= 0.88f;
            }
        }
        __syncthreads();
    }

    for (uint32_t rv = 0u; rv < v_lim; ++rv) {
        float acc = s_gpole[rv][tid];
        if (acc != 0.0f) {
            atomicAdd(&d_grad_poles[(size_t)(v_base + rv) * (size_t)D + col], acc);
        }
    }
}

int cuda_frontend_f2_csr_bwd(
    const uint8_t* d_batch_bytes,
    const uint8_t* d_prev_recent_bytes,
    const uint32_t* d_prev_recent_len,
    const float* d_byte_form_poles,
    const float* d_byte_world_poles,
    const float* d_head_scalars,
    const float* d_hf_bytes,
    const float* d_hw_bytes,
    const uint8_t* d_is_break,
    const int32_t* d_byte_to_pulse,
    const uint32_t* d_T_pulsos,
    const float* d_grad_pulse_hf,
    const float* d_grad_pulse_hw,
    const float* d_grad_hf_bytes_head,
    const float* d_grad_hw_bytes_head,
    float* d_grad_form_poles_out,
    float* d_grad_world_poles_out,
    float* d_grad_ngram_w_out,
    float* d_scratch_byte_ghf,
    float* d_scratch_byte_ghw,
    uint32_t B,
    uint32_t T,
    uint32_t d_form,
    uint32_t d_world,
    uint32_t f2_max_patch_bytes,
    cudaStream_t stream,
    const float* d_prev_f2_s_raw,
    const uint32_t* d_prev_f2_patch_len,
    uint32_t vocab_size,
    float* d_scratch_byte_gms
) {
    (void)d_T_pulsos;
    (void)f2_max_patch_bytes;
    (void)d_prev_f2_s_raw;
    (void)d_prev_f2_patch_len;
    if (B == 0u || T == 0u) return 0;
    if (vocab_size < 2u || (uint64_t)B * (uint64_t)T > (uint64_t)INT32_MAX) return -1;

    size_t bt = (size_t)B * (size_t)T;
    uint32_t gx_bt = (bt > 2147483647ULL) ? 2147483647u : (uint32_t)bt;
    scar_f2_pulse_to_byte_bwd_kernel<<<gx_bt, 128, 0, stream>>>(
        d_hf_bytes, d_hw_bytes, d_is_break, d_byte_to_pulse,
        d_grad_pulse_hf, d_grad_pulse_hw,
        d_grad_hf_bytes_head, d_grad_hw_bytes_head,
        d_scratch_byte_ghf, d_scratch_byte_ghw,
        B, T, d_form, d_world
    );
    SCAR_CUDA_CHECK(cudaGetLastError());

    uint32_t v_tiles = ((vocab_size - 1u) >> 7) + 1u;
    int use_smem_reduce = (d_scratch_byte_gms != nullptr &&
                           d_scratch_byte_gms != d_scratch_byte_ghf &&
                           d_scratch_byte_gms != d_scratch_byte_ghw &&
                           (d_grad_form_poles_out != nullptr || d_grad_world_poles_out != nullptr) &&
                           d_form > 0u && d_world > 0u &&
                           (d_form & 63u) == 0u && (d_world & 63u) == 0u &&
                           v_tiles <= 65535u) ? 1 : 0;

    scar_f2_byte_to_poles_bwd_kernel<<<gx_bt, 128, 0, stream>>>(
        d_batch_bytes, d_prev_recent_bytes, d_prev_recent_len,
        d_byte_form_poles, d_byte_world_poles, d_head_scalars,
        d_scratch_byte_ghf, d_scratch_byte_ghw,
        d_grad_form_poles_out, d_grad_world_poles_out, d_grad_ngram_w_out,
        use_smem_reduce ? d_scratch_byte_gms : nullptr,
        B, T, d_form, d_world, vocab_size
    );
    SCAR_CUDA_CHECK(cudaGetLastError());

    if (use_smem_reduce) {
        uint32_t n_bt_chunks = (bt >= 8192ULL) ? 32u : (uint32_t)((bt + 255ULL) / 256ULL);
        if (n_bt_chunks < 1u) n_bt_chunks = 1u;
        if (n_bt_chunks > 32u) n_bt_chunks = 32u;

        if (d_grad_form_poles_out != nullptr) {
            dim3 grid_form(d_form >> 6, v_tiles, n_bt_chunks);
            scar_f2_poles_smem_reduce_bwd_kernel<<<grid_form, 64, 0, stream>>>(
                d_batch_bytes, d_prev_recent_bytes, d_prev_recent_len, d_head_scalars,
                d_scratch_byte_ghf, nullptr, d_grad_form_poles_out,
                B, T, d_form, vocab_size
            );
            SCAR_CUDA_CHECK(cudaGetLastError());
        }

        if (d_grad_world_poles_out != nullptr) {
            dim3 grid_world(d_world >> 6, v_tiles, n_bt_chunks);
            scar_f2_poles_smem_reduce_bwd_kernel<<<grid_world, 64, 0, stream>>>(
                d_batch_bytes, d_prev_recent_bytes, d_prev_recent_len, d_head_scalars,
                d_scratch_byte_ghw, d_scratch_byte_gms, d_grad_world_poles_out,
                B, T, d_world, vocab_size
            );
            SCAR_CUDA_CHECK(cudaGetLastError());
        }
    }
    return 0;
}

/* ============================================================================
 * 4. Deterministic Zero-Sync 3-Bucket S1 / S2 / Gate G0 Partition + Frontier Scouts
 *    Writes idx_s2, idx_s12 (strictly sorted!) + d_counts[4] in VRAM (0 D2H syncs!)
 * ============================================================================ */

__global__ void scar_s1_g0_partition_3way_kernel(
    const float* __restrict__ d_pulse_surprise,
    const uint32_t* __restrict__ d_T_pulsos,
    float s1_g0_theta,
    float s2_surprise_theta,
    int32_t* __restrict__ d_idx_s2_out,
    int32_t* __restrict__ d_idx_s12_out,
    uint32_t* __restrict__ d_counts_out /* [4]: {n_s2, n_s12, n_g0, total_pulses} */
) {
    /* Single-block warp-ballot order-preserving stream compaction across arbitrary T_pulsos! */
    int tid = (int)threadIdx.x; /* 256 threads = 8 warps */
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ uint32_t s_ws2[8];
    __shared__ uint32_t s_ws12[8];
    __shared__ uint32_t s_wg0[8];
    __shared__ uint32_t s_base_s2;
    __shared__ uint32_t s_base_s12;
    __shared__ uint32_t s_base_g0;

    if (tid == 0) {
        s_base_s2 = 0u;
        s_base_s12 = 0u;
        s_base_g0 = 0u;
    }
    __syncthreads();

    uint32_t total_p = d_T_pulsos[0];
    uint32_t lane_lt_mask = (1u << lane) - 1u;

    for (uint32_t base = 0u; base < total_p; base += 256u) {
        uint32_t p = base + (uint32_t)tid;
        bool valid = (p < total_p);
        float s = valid ? scar_dev_sanitize(d_pulse_surprise[p]) : 0.0f;

        bool is_g0  = valid && (s < s1_g0_theta);
        bool is_s12 = valid && (!is_g0);
        bool is_s2  = valid && (s >= s2_surprise_theta);

        uint32_t m_s2  = __ballot_sync(SCAR_FULL_WARP_MASK, is_s2);
        uint32_t m_s12 = __ballot_sync(SCAR_FULL_WARP_MASK, is_s12);
        uint32_t m_g0  = __ballot_sync(SCAR_FULL_WARP_MASK, is_g0);

        if (lane == 0) {
            s_ws2[warp]  = (uint32_t)__popc(m_s2);
            s_ws12[warp] = (uint32_t)__popc(m_s12);
            s_wg0[warp]  = (uint32_t)__popc(m_g0);
        }
        __syncthreads();

        /* Exclusive prefix sums across the 8 warps */
        uint32_t w_off_s2 = s_base_s2;
        uint32_t w_off_s12 = s_base_s12;
        for (int w = 0; w < warp; ++w) {
            w_off_s2  += s_ws2[w];
            w_off_s12 += s_ws12[w];
        }

        if (is_s2) {
            uint32_t dst = w_off_s2 + (uint32_t)__popc(m_s2 & lane_lt_mask);
            d_idx_s2_out[dst] = (int32_t)p;
        }
        if (is_s12) {
            uint32_t dst = w_off_s12 + (uint32_t)__popc(m_s12 & lane_lt_mask);
            d_idx_s12_out[dst] = (int32_t)p;
        }
        __syncthreads();

        if (tid == 0) {
            for (int w = 0; w < 8; ++w) {
                s_base_s2  += s_ws2[w];
                s_base_s12 += s_ws12[w];
                s_base_g0  += s_wg0[w];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        d_counts_out[0] = s_base_s2;
        d_counts_out[1] = s_base_s12;
        d_counts_out[2] = s_base_g0;
        d_counts_out[3] = total_p;
    }
}

int cuda_s1_g0_partition_3way(
    const float* d_pulse_surprise,
    const uint32_t* d_T_pulsos,
    float s1_g0_theta,
    float s2_surprise_theta,
    int32_t* d_idx_s2_out,
    int32_t* d_idx_s12_out,
    uint32_t* d_counts_out,
    uint32_t max_P,
    cudaStream_t stream
) {
    (void)max_P;
    scar_s1_g0_partition_3way_kernel<<<1, 256, 0, stream>>>(
        d_pulse_surprise, d_T_pulsos, s1_g0_theta, s2_surprise_theta,
        d_idx_s2_out, d_idx_s12_out, d_counts_out
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

/* Frontier Scout Window Scorer (System1CorpusScoutFleet with record_curriculum = False!) */
__global__ void scar_s1_frontier_scout_kernel(
    const float* __restrict__ d_pulse_surprise,
    const float* __restrict__ d_pulse_hw,
    const float* __restrict__ d_value_pole,
    const int32_t* __restrict__ d_pulse_offsets,
    float* __restrict__ d_window_salience_out,
    float* __restrict__ d_grad_value_pole_out,
    uint32_t B,
    uint32_t d_world
) {
    uint32_t b = blockIdx.x;
    if (b >= B) return;
    int tid = (int)threadIdx.x; /* 64 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd_red[2];
    __shared__ float s_wsal;

    int32_t p0 = d_pulse_offsets[b];
    int32_t p1 = d_pulse_offsets[b + 1u];
    if (p1 <= p0) {
        if (tid == 0 && d_window_salience_out != nullptr) d_window_salience_out[b] = 0.0f;
        return;
    }

    /* Phase 1: Salience aggregation across all pulses and full d_world in IEEE-754 double */
    double sal_sum = 0.0;
    for (int32_t p = p0; p < p1; ++p) {
        const float* hw = d_pulse_hw + (size_t)p * (size_t)d_world;
        double dot = 0.0;
        for (uint32_t c = (uint32_t)tid; c < d_world; c += 64u) {
            dot += (double)scar_dev_sanitize(hw[c]) * (double)scar_dev_sanitize(d_value_pole[c]);
        }
        dot = scar_warp_reduce_sum_f64(dot);
        if (lane == 0) sd_red[warp] = dot;
        __syncthreads();
        double v_est = fmin(fmax(sd_red[0] + sd_red[1], -1.0), 1.0);
        double surp  = (double)scar_dev_sanitize(d_pulse_surprise[p]);
        if (tid == 0) {
            double shock = surp - 0.35 * v_est;
            if (shock > 0.0) sal_sum += shock;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float w_sal = scar_dev_clamp_f64_to_f32(sal_sum / (double)(p1 - p0));
        if (d_window_salience_out != nullptr) d_window_salience_out[b] = w_sal;
        s_wsal = w_sal;
    }
    __syncthreads();

    /* Phase 2: 512-channel tiled value_pole gradient accumulation in registers (zero d_world <= 2048 ceiling) */
    if (d_grad_value_pole_out != nullptr && d_world > 0u) {
        double wsal_clamped = fmin(fmax((double)scar_dev_sanitize(s_wsal), 0.0), 2.0);
        double sal_gain = (1.0 + 0.5 * wsal_clamped) / ((double)B * (double)(p1 - p0));
        double vp_cap   = 0.02 * (double)FLT_MAX / (double)((B > 0u) ? B : 1u);
        for (uint32_t c0 = 0u; c0 < d_world; c0 += 512u) {
            uint32_t cnt = (c0 + 512u <= d_world) ? 512u : (d_world - c0);
            double g_acc[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            for (int32_t p = p0; p < p1; ++p) {
                const float* hw = d_pulse_hw + (size_t)p * (size_t)d_world;
                double dot = 0.0;
                for (uint32_t c = (uint32_t)tid; c < d_world; c += 64u) {
                    dot += (double)scar_dev_sanitize(hw[c]) * (double)scar_dev_sanitize(d_value_pole[c]);
                }
                dot = scar_warp_reduce_sum_f64(dot);
                if (lane == 0) sd_red[warp] = dot;
                __syncthreads();
                double v_est = fmin(fmax(sd_red[0] + sd_red[1], -1.0), 1.0);
                double surp  = (double)scar_dev_sanitize(d_pulse_surprise[p]);
                double err   = v_est - surp;
                for (uint32_t slot = 0u; slot < 8u; ++slot) {
                    uint32_t k = (uint32_t)tid + (slot << 6);
                    if (k < cnt) {
                        g_acc[slot] += err * (double)scar_dev_sanitize(hw[c0 + k]);
                    }
                }
                __syncthreads();
            }
            for (uint32_t slot = 0u; slot < 8u; ++slot) {
                uint32_t k = (uint32_t)tid + (slot << 6);
                if (k < cnt) {
                    float gv = scar_dev_clamp_f64_to_f32(fmin(fmax(g_acc[slot] * sal_gain, -vp_cap), vp_cap));
                    if (fabsf(gv) > 1e-18f) {
                        atomicAdd(&d_grad_value_pole_out[c0 + k], gv);
                    }
                }
            }
            __syncthreads();
        }
    }
}

int cuda_s1_frontier_scout_score_windows(
    const float* d_pulse_surprise,
    const float* d_pulse_hw,
    const float* d_value_pole,
    const int32_t* d_pulse_offsets,
    float* d_window_salience_out,
    uint32_t B,
    uint32_t d_world,
    int record_curriculum,
    cudaStream_t stream,
    float* d_grad_value_pole_out
) {
    /* Enforce strict curricular isolation (AGENTS.md § 4.2 #11: record_curriculum MUST be False!) */
    if (record_curriculum != 0) return -3;
    if (B == 0u) return 0;
    scar_s1_frontier_scout_kernel<<<B, 64, 0, stream>>>(
        d_pulse_surprise, d_pulse_hw, d_value_pole, d_pulse_offsets,
        d_window_salience_out, d_grad_value_pole_out, B, d_world
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}
