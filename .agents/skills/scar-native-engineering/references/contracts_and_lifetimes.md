# Contratos Binários, Escalares e Vida Útil de Buffers em `native/`

## 1. Tabela Canônica de `SCAR_LID_HEAD_SCALARS` (`[16]` `float32`)

| Índice | Símbolo | Init $T=0$ | Clamp `[lo, hi]` | Papel no Forward | Kernel / Estágio do Adjunto Analítico |
| :-: | :--- | :-: | :-: | :--- | :--- |
| `0` | `mix_w0` | `0.22f` | `[0.05f, 2.50f]` | Peso da âncora de forma `cf` no readout | `scar_simplex_head_grad_poles_gemm_bwd_kernel` (`uvv_titan_engine.cu`) / `scar_lean_cpu.c` |
| `1` | `mix_w1` | `0.22f` | `[0.05f, 2.50f]` | Peso da âncora de mundo `cw` no readout | `scar_simplex_head_grad_poles_gemm_bwd_kernel` / `scar_lean_cpu.c` |
| `2` | `mix_w2` | `0.56f` | `[0.05f, 2.50f]` | Peso da âncora de bus `cb` no readout | `scar_simplex_head_grad_poles_gemm_bwd_kernel` / `scar_lean_cpu.c` |
| `3` | `head_temp` | `10.0f` | `[0.50f, 16.0f]` | Temperatura base $T_0$ do readout `Tsallis-1.5` | `scar_simplex_head_act_pullback_kernel` (`inv_1pa * S_comb`) |
| `4` | `cap_gain` | `0.35f` | `[0.00f, 4.00f]` | Ganho epistêmico adaptativo $T_{\text{eff}} = T_0 / (1 + \frac{\text{cg}}{1 + 6 m_8})$ | `scar_simplex_head_act_pullback_kernel` (`d(T_eff)/d(cg) * S_comb`) |
| `5` | `reflex_temp` | `8.0f` | `[0.50f, 16.0f]` | Temperatura do sensor reflexo `Tsallis-1.5` | `scar_frontend_reflex_tsallis_and_dz_kernel` (`frontend_f2_scouts.cu`) / `scar_lean_cpu.c` |
| `6..12` | `ngram_w[0..6]` | `{0.40..0.04}` | `[0.01f, 2.00f]` | Pesos das 7 ondas esféricas causais `{0,1,2,3,5,8,13}` | `scar_f2_byte_to_poles_bwd_kernel` (`frontend_f2_scouts.cu`) / `scar_lean_cpu.c` |
| `13` | `tier_mix[0]` | `1.0f` / `0.50f` | `[0.10f, 2.00f]` | Peso do ramo rápido `Chunkwise WY` no bus `SCache` | `scar_scache_bus_bwd_kernel` (`uvv_titan_engine.cu`) / `scar_lean_cpu.c` |
| `14` | `tier_mix[1]` | `0.0f` / `0.25f` | `[0.00f, 2.00f]` | Peso do ramo `SlidingRing + USCARv2` (Titan) | `scar_scache_bus_bwd_kernel` (`uvv_titan_engine.cu`) |
| `15` | `tier_mix[2]` | `0.0f` / `0.25f` | `[0.00f, 2.00f]` | Peso do ramo `Biorthogonal + Tri-Compass` (Titan) | `scar_scache_bus_bwd_kernel` (`uvv_titan_engine.cu`) |

---

## 2. Vida Útil das Fatias de `d_seq_ws` em `uvv_titan_engine.cu`

Ao alterar `scar_titan_ensure_seq_ws` ou `scar_titan_cuda_train_step_no_grad`, respeite estritamente os intervalos de vida útil:

- **Vivas desde o Estágio 1 (Front-End) até o Estágio 5 (Pullback Front-End):**
  `o_b_ids`, `o_hf_raw`, `o_hw_raw`, `o_surp`, `o_p_off`, `o_b2p`, `o_p_st`, `o_p_len`, `o_p_surp`, `o_p_ctrl`.
- **Vivas desde o Estágio 2/3 (SCache & Macro-Ciclos) até o Estágio 4 (Reversão Simplética & WY Reverso):**
  `o_q_all`, `o_k_all`, `o_v_all`, `o_b_all`, `o_w_init`, `o_hf_p`, `o_hw_p`, `o_bus_p`, `o_idx_s12`, `o_idx_s2`, `o_t_cnts`.
- **Viva entre `scar_launch_simplex_head_logits_fwd` e `scar_launch_simplex_head_and_p1_bwd`:**
  `o_m8` (`[B * T]` floats guardando a margem top-8 $m_8$ de cada byte antes do escalonamento por $T_{\text{eff}}$).
- **Pre-alocações dedicadas e reuso em `d_seq_arena` (`0` `cudaMallocAsync` em regime permanente):**
  - `o_ref_invn`: `[V]` `double` (`8B`-aligned via `SCAR_ALIGN64`), vivo apenas durante o Estágio 1 (`cuda_frontend_f2_csr_fwd`).
  - `o_mos_gq`: `[E * r_m, 3 * max_d + d_bus + 8]` `float`, vivo apenas dentro de `cuda_mos_grouped_2bit_bwd` no Estágio 5a.
  - `o_muon_wrk`: `[2 * max(V,E) * max(d_form,d_world,d_bus) + ...]` `float`; reutilizado com segurança no Estágio 1 como `d_reflex_gpoles_ws [V, d_form]` (morto antes do Estágio 6/7 de Muon).
  - `o_act_h` (`d_ghfb_ws`), `o_act_hy` (`d_ghw_ws`), `o_act_bp` (`d_gbus_ws`): mortos após o Estágio 4 (`forward`) / Estágio 5b, reutilizados no Estágio 5c dentro de `scar_launch_simplex_head_and_p1_bwd`; além disso, `o_act_h` (`[max_P, max_d >= d_world]`) fica morto após o Estágio 7 e é reutilizado no Estágio 9 como `d_scratch_byte_gms` na redução `SMEM` bijetiva de `cuda_frontend_f2_csr_bwd` (`0` bytes extras de VRAM).
  - `o_uvv_ext`: slab dedicado disjunto em `d_seq_arena` dimensionado para `uvv_tile_r = 512` (`max_plastic_I <= 2048`) ou `256` (`max_plastic_I > 2048`): `3 * uvv_tile_r * max_plastic_I + (uvv_tile_r >> 5) * 1024 + 2 * max_P * 32` floats, passado como `d_ext_work` (junto com `d_g_rot` como `d_ext_x_rot`) nas 7 chamadas `scar_step_e8_plastic`, mantendo `ScarStreamingE8Accum::workspace_bytes < 4.5 MiB` intacto.
- **Janela Tripartida Segura de `o_logits` (`[B * T, V]`):**
  1. No Estágio 1 (`cuda_frontend_f2_csr_fwd`), `o_logits` serve incondicionalmente como workspace `d_reflex_z_ws` (`2 <= V <= 65535`) antes do readout existir (`scar_reflex_cos_gemm_fwd_kernel` -> `scar_frontend_reflex_tsallis_and_dz_kernel` -> GEMMs bwd).
  2. No Estágio 4 (`scar_launch_simplex_head_logits_fwd`), `o_logits` recebe os logits finais do head e permanece intacto até `scar_tsallis15_loss_bwd` concluir.
  3. No Estágio 5c (`scar_launch_simplex_head_and_p1_bwd`), com os logits já consumidos por `d_probs`, `o_logits` serve primeiro como `d_mteff_ws` e depois como `d_cw_out` em `scar_simplex_head_p1_cw_gemm_kernel`.

---

## 3. Invariantes de Segurança por Formato de Container (`native/include/scar_containers.h`)

1. **`.scar v6` (`SCARv6\0\0`):**
   - `numel` em `[1, 0x7FFFFFFF]`; `scar_v6_max_encoded_bytes` verifica overflow em `size_t` e teto `UINT32_MAX` nos offsets `codes_offset`, `scales_offset`, `masks_offset`, `spikes_offset`.
   - `scar_v6_decode_f32_from_buf` verifica `hdr_crc32`, `payload_crc32`, alinhamento (`scales` `4B`, `masks` `8B`, `spikes` `4B`), finitude de escalas e `scar_spans64_verify_disjoint` sobre os 5 intervalos (`[0,64)`, `codes`, `scales`, `masks`, `spikes`).
2. **`.sfield.scar v9` (`SCARFDv9`):**
   - `desc_offset >= 64` (`8B`-aligned), todos os `byte_offset >= 64` (`64B`-aligned).
   - Todo descritor deve ter `layer_id != 0`, sem duplicatas de `layer_id`, e `scar_spans64_verify_disjoint` deve aprovar `[0,64)`, a tabela de descritores e todos os `num_descriptors` tensores em `scar_container.c`, `scar_engine_cpu.c`, `scar_metal_infer.mm`, `uvv_titan_engine.cu` e `scar_cli.c`.
3. **`.uscar v2` (`USCARv2\0`):**
   - Intra-bucket estrito: `poles_block_off + poles_len <= dual_poles_off`, `dual_poles_off + poles_len <= cholesky_l_off`, `cholesky_l_off + chol_len <= self_gain_off`.
   - Bijeção ativa: para todo slot ativo (`!(flags & USCAR_FLAG_WIPED_0X00) && r_eff > 0`), `1 <= r_eff <= max_rank`, `bucket_id < num_buckets`, `local_slot < dir[bucket_id].leaf_count`, `slot_meta_ids[local_slot] == cid` e par `(bucket_id, local_slot)` único.
   - Disjunção global (`scar_spans64_verify_disjoint`) sobre `[0,64)`, `dir`, `meta`, centroides/slabs de todos os buckets e todos os slots de cartucho **antes** de calcular `slot_crc32` ou atualizar `payload_crc32` incremental em $\text{GF}(2)$.
4. **`.scarshard` (`SCSHARD1`):**
   - `64 <= offsets_off`, `offsets_end = offsets_off + (num_sequences + 1) * 8 <= bytes_off`, offsets monotônicos iniciando em `0` e terminando em `total_bytes`.
5. **`.stel` (`SCARTEL1`):**
   - `ring_capacity > 0`, `write_head < ring_capacity`, `(total_steps_logged == 0) => (write_head == 0)` e `frame_stride_bytes >= sizeof(uint64_t) + (16 + num_layers + num_mos_experts) * sizeof(float)`.

---

## 4. Mapa de Slots de `ScarStreamingE8Accum::d_scalars` (`[64]` `float32`) e Invariantes `UVV` / `ATLS` (`e8_substrate.cu`)

| Caminho / Função | Slots Usados em `accum->d_scalars` | Papel e Invariante de Disjunção |
| :--- | :--- | :--- |
| **`cuda_uvv_step_local_tiled`** | `[0]` (`g_tau`), `[1]` (`g_gam`), `[8 .. 8 + ceil(tile_rows/32) - 1]` (`frob_sq_tile`, até `56` slots -> `tile_rows <= 512`, `n_ns_tiles <= 16`) | Acumulados no passo tiled antes de `scar_uvv_update_tau_gamma_saddle_kernel`; se `do_heal_atls != 0`, `scar_run_atls_pass_internal` executa estritamente **após** o consumo de `[0..1]`. |
| **`scar_run_atls_pass_internal`** | `[0..3]` (zerados antes de `gamma_scar` global; `[0..1]` `{num_gam, den_gam}`), `[4..5]` (`d_tau_gamma_new`), `[6..7]` (`d_tau_gamma_orig`) | `[6..7]` (junto com `d_codes_orig`, `d_a_orig`, `d_b_orig`) é fotografado **uma única vez antes de `p = 0`**. Em cada passe `p`, `scar_atls_rank_quant_b_and_alpha_kernel` reduz $\alpha_r = \langle R^{(-r)}, b_r a_r^T \rangle / (\|b_r\|_2^2 \|a_r\|_2^2)$ em SRAM (`sd_a[8], sd_b[8]`) para `d_alpha_r[0..eff_rs-1]`, e `[0..3]` é zerado antes de `scar_atls_accum_gamma_ls_kernel` acumular `{num_gam, den_gam}` em `[0..1]`. |
| **`cuda_uvv_fold_fast_scar_into_vernier`** | `[2..3]` (`{mean_sq_all, act_frac}`), `[4]` (`alpha`) | Mede `rms_act = sqrt(mean_sq_all / act_frac)` apenas em blocos-8 não-vácuo (`blk8_sq > 1e-10`) sobre a casca canônica `Gosset E8` (`RMS == 1.000`) e aplica `alpha <= 1.0f` **somente** se `rms_act > 1.15` com `r_fast > 0`. |

### Regras Críticas de Cristal Aninhado (`0.0-ULP`), Deflação `ATLS`, Promoção 7-Eixos e Resfriamento `QMC`
1. **Escape sem Armadilha de Vácuo (`0x00` / $D_8$):** `scar_uvv_commit_vernier_crystal_kernel` deve codificar `best_code` sobre `w_base_target = c_lut_e8[old_c] + (q_old + dq) * v_del` **sem clampar** `q_old + dq` antes de `scar_dev_encode_e8_lut_f64`; o clamp para `[q_lo, q_hi]` ocorre exclusivamente sobre o resíduo recentrado em `new_c`.
2. **Operador `Forward` / `bwd_x` no Cristal Aninhado (`0.0-ULP` em Todas as Trocas de Marcha e Exportação):**
   - Em `ScarTitanCudaEngine` (`uvv_titan_engine.cu`), todo `ScarCudaE8PlasticOp` executa `forward` e `bwd_x` estritamente sobre `(d_codes_u8, nullptr, 0u, d_ta_2bit, d_tb_2bit, nullptr, nullptr, ..., r_fast = 0)`, enquanto `scar_step_e8_plastic` (`cuda_uvv_step_local_tiled`) atualiza o estado de fase composto `(d_codes_u8, d_vor, bp_f16 @ ap_f16, d_mom_q, d_ta_2bit, d_tb_2bit, d_tau_gamma)` com `do_step_tern = has_tern` em todas as marchas `{0, 4, 8}`.
   - `scar_stage_op_gear` chama `cuda_uvv_switch_gear_buffers` em modo **pura-fase (`d_codes_u8 = nullptr`)**: converte apenas `old_vor + sqrt(I) * bp @ ap` para `new_vor` (envelope homotético `16:1` `[-128, +112]` em `8-bit`, `[-8, +7]` em `4-bit`, ou *carry* em espaço padrão para `d_new_mom_q` quando `new_bits == 0`), mantendo `(d_codes_u8, d_ta_2bit, d_tb_2bit, d_tau_gamma)` bit-a-bit intactos (`max_abs_diff == 0.0f`, `logit_cos == 1.0000000` em `8 <-> 4 <-> 0` e em `anneal_and_export_v9`). Chamadas diretas standalone a `cuda_uvv_switch_gear_buffers` com `d_codes_u8 != nullptr` continuam suportando re-snap opcional de `d_codes_u8`.
   - `scar_flush_op_crystal` é não-destrutivo (`return 0` após validação de ponteiros), preservando a fase sub-Voronoi durante *checkpoints* intermediários `.sfield.scar v9`.
3. **Ciclos Simpléticos Colineares (`scar_seed_collinear_cayley_flow_e8`, `m >= M0`):** Semeie sempre `codes_bot == codes_top`, **`tb_bot = -tb_top`** (antissimétrico `01 <-> 10`, mascarando `r_idx >= rs` com `00`) e **`gamma_scar = 0.0f`** no Dia 0 ($U \equiv V \implies R(\Delta t) = I$, `handoff_logit_cos == 1.0000000`).
4. **Deflação `ATLS` Posto-a-Posto, Máscara `r_s % 4 != 0` e Resfriamento `Cosine lr + Noble-8 QMC`:**
   - `scar_run_atls_pass_internal` executa deflação ortogonalizada posto-a-posto (`r = 0 .. eff_rs - 1`, `d_alpha_r` em `[eff_rs]` floats, `0` matrizes `[O, I]`) mascarando sempre os bits superiores de `(r_s + 3) >> 2` quando `(r_s & 3) != 0`, e zera `d_bp_f16` ao final.
   - `scar_train_main.cu`, `scar_lean_main.c` e `ScarAutoGrowConfig` (`scar_titan_cuda_auto_grow_train`) expõem `--cosine-lr` e `--lr-min-scale <float>` (`[0.0, 1.0]`, aceitando subnormais IEEE-754 `1e-42`, default `0.10`, fail-closed fora do intervalo), acoplados ao resfriamento determinístico do dither `Noble-8 QMC` estrito em `(-0.5, +0.5)`: `dither_amp = fminf(0.25f, 8.0f * lr)` em `e8_substrate.cu` (idêntico a `0.25f` para `lr >= 0.03125f`) e `qmc_amp = fminf(0.35f, 10.0f * lr_e8_c)` em `scar_lean_cpu.c` (idêntico a `0.35f` para `lr_e8 >= 0.035f`).

---

## 5. Contratos Estritamente $\mathcal{O}(1)$ do `Chunkwise WY` em SRAM Cooperativa e Gating Zero-Sync `RRR` (`scache_uscar_rrr.cu`)

1. **Inversão Unitária em SRAM (`N = L_m^{-1}`, `diag(N) == 1.0f`) e Orçamento `<= 48 KiB`:**
   - `scar_dev_wy_invert_unit_lower64_inplace` inverte a matriz triangular inferior unitária `s_L[64][65]` *in-place* para `N = L_m^{-1}` (`N[i][i] = 1.0f`) em `C <= 64` passos cooperativos (`#pragma unroll 1`, barreiras `__syncthreads()` 100% uniformes). Manter `beta[c]` fora de `N` preserva toda a faixa dinâmica `FP64` do produto `(double)s_bet[c] * (vc_s - g_inc * w0_k_d)` antes da conversão para `float32` em `s_rhs_warp[4][64]`.
   - Orçamento estrito de `__shared__` por CTA (`sm_75..sm_120`):
     - `scar_wy_fwd_scan_kernel`: **`38,664 B` (`37.76 KiB < 48 KiB`)** (`s_cprod[65]`, `s_dec_end[64]`, `s_wq_warp[4][64]` em `double`; `s_L[64][65]`, `s_kq[64][65]`, `s_bet[64]`, `s_rhs_warp[4][64]`, `s_u_warp[4][64]` em `float`).
     - `scar_wy_bwd_scan_kernel`: **`40,744 B` (`39.79 KiB < 48 KiB`)** (`s_cprod[65]`, `s_dec_end[64]`, `sd_red[4]` em `double`; `s_L[64][65]`, `s_u_chunk[64][65]`, `s_bet[64]`, `s_rhs_warp[4][64]`, `s_u_warp[4][64]`, `s_vec_s[512]`, `s_vec_s2[512]` em `float`).
2. **Cache $\mathcal{O}(1)$ `g_u_ext` em `d_wy_ckpt` (Zero Fita $\mathcal{O}(T/C)$ e Zero Recomputação $\mathcal{O}(C^2)$ em `d_sub > 64`):**
   - Jamais aloque fitas transientes `[max_chunks * G, dk, dk]` proporcionais a $T / C$.
   - Quando `d_sub > 64 && d_key >= C_max && slots_per_bg >= 8` (como `D = 512` onde `d_sub = 128, d_key = 256` ou `Gate 10.1c` onde `d_sub = 1024, d_key = 2560`), `scar_wy_bwd_scan_kernel` reutiliza `1` slot fixo da arena $\mathcal{O}(1)$ `d_wy_ckpt` (`g_u_ext = bg_base + 3 * mat_sz`, `[C_max, d_sub] <= d_sub * d_key`) para cachear `u_chunk[c][s]` em todos os canais `s >= 64` com `0` bytes extras de VRAM.
3. **Gating 100% Zero-Sync de `.uscar v2` e `RRR` Online:**
   - `cuda_uscar_route_e8_top_buckets` e `scar_uscar_eval_top_buckets_kernel` aceitam `d_total_minted` (quando `!require_room`) e `d_gate_nonzero` (`d_any_tr`), abortando em $\mathcal{O}(1)$ na própria GPU (após zerar `d_out_bus_delta` e preencher `-1` em `d_out_top_buckets`) sem nenhum `cudaMemcpy` D2H ou sincronismo de stream.

---

## 6. Contratos `Marco M5 Seção 2` — `2-Slice FP16 Dekker-WMMA`, GEMMs Zero-Atomic `Reflex`/`SimplexHead` e `MoS` Multi-CTA

1. **`2-Slice FP16 Dekker-WMMA` (`m16n16k16` `FP16 -> FP32`) + Equilibração `2^E` por Linha/Tile (`e8_substrate.cu`, `uvv_titan_engine.cu`, `frontend_f2_scouts.cu`):**
   - Toda coordenada de `Gosset E8` (`{0, ±1.0, ±1.5, ±2.0}`) + `Vernier` (`4-bit` $2^{-4}$, `8-bit` $2^{-7}$) possui no máximo `9` bits de mantissa binária, convertendo-se para `1` única fatia `__half` com **`0.0-ULP` de erro**.
   - Ativações e gradientes `float32` são equilibrados por linha/tile via `scar_pow2_scales_from_amax_2e` para `[-2.0f, +2.0f]` (`0.0-ULP` de perda de mantissa, imune a `±FLT_MAX`, `1e20`, `1e-20`, subnormais `1e-42`, `±0.0`, `NaN`) e divididos em `2` fatias `FP16` (`h_hi = __float2half_rn(v)`, `h_lo = __float2half_rn((v - __half2float(h_hi)) * 2048.0f)`), reconstruindo **`22+` bits de mantissa `FP32`** via `WMMA(X_hi, W_h) + (1/2048) * WMMA(X_lo, W_h)` (ou `4` produtos `mma_sync` `hi*hi + (lo*hi + hi*lo)/2048 + lo*lo/4194304` em GEMMs `float x float`).
   - Regras de hardware `nvcuda::wmma`: proteja com `#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)` (mantendo fallback `FP32` em SMEM para `sm < 70`), alinhe os strides `__shared__` a múltiplos de `8` `__half` (`16B`, ex.: `64` ou `72`) e `4` `float` (`16B`), execute `load_matrix_sync` / `mma_sync` / `store_matrix_sync` de forma `100%` uniforme nas 32 lanes do warp e respeite `<= 48 KiB` de `__shared__`/CTA.
2. **GEMMs Tiled/`WMMA` Zero-Atomic em `Reflex` e `SphericalCapSimplexHead`:**
   - **Sensor Reflexo (`frontend_f2_scouts.cu`):** proibido iterar `for (c = 0; c < d_form; ++c)` por thread `v_idx` ou acumular `d_reflex_grad_poles [V, d_form]` via `atomicAdd` escalar por byte. Normalize `REFLEX_POLES` uma vez (`<<<V, 128>>>`), materialize `hf_prev` causal, avalie cossenos `[BT, V]` em `d_reflex_z_ws` (`o_logits`), acumule `dz^T @ hf_prev` sem escalar em `d_reflex_gpoles_ws` (`o_muon_wrk`) e projete no espaço tangente $P_{u_v^\perp}$ com escala uniforme `inv_pn` **antes** do clamp `float32` + `+=` (preservando direção e `<gtan, u> == 0` mesmo em `1e-42f`), sem nenhum `atomicAdd` em polos.
   - **`SphericalCapSimplexHead` (`uvv_titan_engine.cu`):** cossenos `(cf, cw, cb)` no `forward` (reunindo `pulse_hw` e `pulse_bus` via `d_byte_to_pulse[bt]` dentro do loader de tile sem alocar buffers extras `[B*T, D]`) e gradientes `d_grad_out_{form,world,bus} [V, D]` no `backward` operam por GEMMs Tiled/`WMMA` com **`0` `atomicAdd` nos polos de saída**, preservando exatamente `HEAD_SCALARS[0..4]`, `m_8` (`o_m8`), abstenção `0x00` e `P1` contrastivo.
3. **`Grouped 2-Bit MoS` Multi-CTA & Gram Cooperativo `Cayley–Woodbury` (`cayley_mos_grouped.cu`):**
   - `cuda_mos_grouped_2bit_fwd` e `cuda_mos_grouped_2bit_bwd` despacham os pares ativos roteados em chunks paralelos multi-CTA (`dim3(E, grid_chunks)`), reduzindo gradientes locais em SMEM antes de `1` única redução por tile limitada a `[-atomic_cap_cta, +atomic_cap_cta]` (`atomicAdd` zero-overflow entre CTAs) e aplicando `scar_dev_apply_rational_c1_row_update` em `<<<dim3(E, gy_rm, 1u), 128>>>` passando **`expert_id` explícito** (nunca `blockIdx.x` bruto) na semente `Noble-8 QMC`, preservando `<gtan, w> == 0` e determinismo exato.
   - `scar_cayley_schur_strang_fwd_kernel` e `scar_cayley_adjoint_halfstep_kernel` constroem `s_vtu`, `s_vtv`, `s_utu` e os vetores RHS cooperativamente entre os 4 warps sobre tiles de `D` em SMEM, eliminando barreiras seriais $\mathcal{O}(r^2)$.

---

## 7. Contratos `Marco M5 Seção 3` — Pullback Ternário Fatorado Zero-Atomic, Tiles Largos `UVV`, `E8` Octad-8 e `F2` SMEM Bijetivo

1. **Pullback Ternário Fatorado Zero-Atomic `2-Slice FP16 Dekker-WMMA` (`e8_substrate.cu`):**
   - Proibido acumular gradientes ternários `ga [r_s, I]` e `gb [O, r_s]` por `atomicAdd` escalar sobre `N * O * I` elementos.
   - `cuda_uvv_step_local_tiled` aplica `FWHT-64` uma única vez (`scar_uvv_tern_prep_xrot_kernel`, usando `d_ext_x_rot = d_g_rot`), projeta `XA = X_rot @ A_pre^T` e `DYB = clamp(dY) @ B_pre` via `Dekker-WMMA` (`b_is_exact_half = 1`), acumula `g_gamma` em `FP64` (`<= 256` CTAs) e forma `ga = sc_tern * (DYB^T @ X_rot)` e `gb = sc_tern * (clamp(dY)^T @ XA)` com **`0` `atomicAdd`**.
   - Preserva semântica exata pré-update `(A_pre, B_pre)` tanto no caminho rápido `r_s <= min(32, tile_rows)` (`0` cópias de snapshot) quanto em posto irrestrito `r_s > min(32, tile_rows)` via `d_a_snap`, suportando `O` arbitrário (não múltiplo de 64) e `n_act < N` ou `n_act == 0`.
2. **Tiles Largos `UVV` via Arena (`o_uvv_ext`), `Newton–Schulz` Multi-Tile + `0.0-ULP` SMEM Gram e Codificador `E8` Octad-8 Cooperativo (`e8_substrate.cu`, `uvv_titan_engine.cu`):**
   - `ScarStreamingE8Accum` permanece estritamente `< SCAR_MAX_STREAM_WORKSPACE_BYTES` (`4.5 MiB`, `Gate 10.1a`); tiles largos `256..512` linhas (`n_ns_tiles <= 16 <= 56` slots em `accum->d_scalars[8..63]`) são providos exclusivamente via `d_ext_work = o_uvv_ext` em `d_seq_arena`.
   - `scar_ns_tile32_gram_bmat_kernel` (compartilhado entre `UVV` e `Riemannian Muon`) carrega `s_x[32][65]` (`12.25 KiB < 48 KiB`) com ordem exata de soma `0.0-ULP` e é despachado em paralelo sobre todos os `n_ns_tiles`.
   - `scar_dev_encode_e8_lut_octad8_f64` ocupa os `64` threads da CTA (`8` lanes contíguas por octade, `32` códigos/lane + torneio `__shfl_xor_sync` na ordem total estrita `(score DESC, half_n2 ASC, c ASC)`, `0.0-ULP` bit-idêntico a `scar_dev_encode_e8_lut_f64`), reduzindo `row_flips` explicitamente sobre **ambos** os warps via `__shared__ uint32_t s_flips[2]`.
3. **Pullback `F2` Cacheado em Registradores + Redução `SMEM` `Block-64` Bijetiva (`frontend_f2_scouts.cu`, `uvv_titan_engine.cu`):**
   - `scar_f2_pulse_to_byte_bwd_kernel` (`r_af[8]`, `r_aw[8]`) e `scar_f2_byte_to_poles_bwd_kernel` (`r_acc_f[8]`, `r_acc_w[8]`, `r_ms_w[8]`) eliminam `4x` gathers aleatórios de 19 taps; quando `d_scratch_byte_gms != nullptr` (`d_act_h` livre no Estágio 9), os acumulados por byte `(ghf, ghw, gms)` são reduzidos por `scar_f2_poles_smem_reduce_bwd_kernel` (`64` threads, `s_gpole[128][65] = 32.5 KiB` + `s_g1/s_g2 = 0.5 KiB` = `33.0 KiB` total `< 48 KiB`, `0` atomics em SMEM via índice bijetivo `(tid + (sh & 63)) & 63`, skip rápido CTA-uniforme `any_hit`), suportando qualquer `V >= 2` (`V = 256`, `V = 259`, etc.).
4. **Profiler Zero-Overhead Opt-In (`SCAR_CUDA_PROFILE_STAGES=1`, `uvv_titan_engine.cu`):**
   - `ScarCudaStageProfiler` só cria/registra `cudaEvent_t` quando `SCAR_CUDA_PROFILE_STAGES=1` **e** `sync_metrics_to_host != 0`, reportando o breakdown de 9 estágios estritamente após o `cudaStreamSynchronize` já existente da fronteira de métricas (`0` sincronismos extras no hot path).

---

## 8. Contratos da Avaliação Canônica Soberana (`Onda 1` — `AGENTS.md §4.3`) & Armadilhas Anti-Regressão

1. **Perda Exata Fenchel–Young `Tsallis-1.5` (`scar_tsallis15_fenchel_young_loss_f64` em `scar_math_2e.h`):**
   - Bissecção de 52 iterações em `FP64` invariante a translação (`z_i - z_max`), garantindo $L_{\text{FY}}(z, y) = \tau + \frac{2}{3}\sum p_i^{3/2} - (z_y - z_{\max}) + \frac{4}{3} \ge 0$ (`0` Softmax/cross-entropy).
   - Em `target_y >= V` ou `V == 0` / `scores == NULL`, zerar explicitamente `out_probs_opt[0..V-1]` e `*out_support_cnt_opt = 0` antes de retornar `0.0`.
   - No fallback de empate degenerado (`sum_p <= 1e-18`), separar `raw_tie` (contagem para probabilidade uniforme `1 / raw_tie`) de `eff_tie` (suporte ativo) para evitar `div/0` em extremos `±INFINITY`/`±FLT_MAX`.
2. **Alinhamento Causal Multi-Janela `SCache` $\mathcal{O}(1)$ (`scar_canonical_eval_run_backend` em `scar_engine_cpu.c`):**
   - Cada janela `w in [0 .. W-1]` avalia `t_lim = (w + 1u < W) ? T : (T - 1u)` alvos causais (`nxt_gidx = w * T + t + 1`), somando exatamente `B * (W * T - 1)` alvos sem perder fronteiras entre janelas nem duplicar `0x00` OOC em `stream_ooc[nxt_gidx]`.
   - Para vocabulários `V < 256` onde alvos são reduzidos módulo `V`, proteger `false_vac_hits` com `if (tgt != 0u && actions[idx] == 0u) ++false_vac_hits;` para jamais contar um alvo real mapeado a `0` como falso vácuo.
3. **Armadilha Objective-C ARC `NS_RETURNS_INNER_POINTER` em `scar_metal_infer.mm`:**
   - Jamais passar `id<MTLBuffer> __autoreleasing*` em helpers internos chamados por funções C (`validate_metal_bus_state`): usar sempre `__strong id<MTLBuffer>*`.
   - Sempre envolver `[st_buf contents]` (`NS_RETURNS_INNER_POINTER`, que emite `_objc_retainAutorelease`) num `@autoreleasepool { ... }` local, além do `@autoreleasepool` externo em `scar_metal_evaluate_canonical`, evitando retenção $\mathcal{O}(W)$ de `MTLBuffer` quando chamado de threads C puras sem pool.
4. **`VirtualGhostJumpDelta` em GPU Sem Teto Host de `8 MiB` & Sem Duplicação `T < 64`:**
   - `scar_metal_speculative_ghost_jump` (`gj_ws_buf`) e `scar_titan_cuda_speculative_ghost_jump` (`d_seq_arena`) nunca dereferenciam `gj->delta_arena`: para `SCAR_EVAL_BACKEND_CUDA` e `SCAR_EVAL_BACKEND_METAL`, inicializar um descritor leve (`delta_arena = NULL, byte_footprint = 0u`) com validação *fail-fast* de dimensões (`(d_form & 63) == 0` em CUDA; `d_form/d_world/d_bus <= 2048, d_key <= 1024` em Metal), permitindo `d_world >= 4096, K=16, H=16` em CUDA.
   - Em rollouts iterativos sobre `st_stream` já populado, passar apenas os bytes recém-gerados `(rep.ghost_sample_utf8, gen_len)` (`gen_len = 0` na iteração `0`), evitando duplicar o contexto quando `T < 64`.
5. **Auditoria `.uscar v2` & Ciclo de Vida de VRAM em `scar_train_main.cu`:**
   - Contagem de cartuchos ativos `.uscar v2` (`scar_canonical_count_uscar_active`) deve validar `uscar_v2_verify_full_bytes` -> `uhdr.d_world == ops->d_world && uhdr.d_bus == ops->d_bus` -> iterar estritamente `0 .. uhdr.num_cartridges - 1` (ignorando cauda não cunhada) -> cruzar com `sum(bkt.active_count)`.
   - Em `scar_train_main.cu` (`--val-shard` / `--eval-windows`), verificar `scar_shard_verify_mmap` **antes** do treino (fechando o mmap em todos os caminhos de retorno) e liberar `h_batch`, `h_ooc`, `bus_state` e `eng` de treino **antes** de chamar `scar_titan_cuda_evaluate_canonical`, evitando pico duplo de VRAM e conflito de `mmap` gravável em `.uscar v2`.
   - Em harnesses de treino/auto-crescimento, inicializar todo `ScarMmapView` com `.fd = -1` (nunca `0`, evitando `close(0)` em cleanup), verificar retornos de cópias atômicas `.tmp` + `rename` e preservar sempre **ambos** os pares `best` e `final` (`.sfield.scar` + `.uscar`).

---

## 9. Onda 2 — Contratos de Cicatriz Unificada, `ATLS ap_f16`, `Frontier Scouts` & Validação `.sfield.scar v9`

1. **Cicatrizes Ternárias `2-bit` em `POINT3D_VEL`, `MIX_W` e `MIX_F` (`SCAR_LID_*_TA/TB`):**
   - `SCAR_LID_POINT3D_VEL_TA/TB` (`221/222`), `SCAR_LID_MIX_W_TA/TB(m)` (`+22/+23`) e `SCAR_LID_MIX_F_TA/TB(m)` (`+24/+25`) elevam `max_descs = 40 + 26 * M` (`SCAR_MAX_MACRO_CYCLES = 2038`, `max lid = 65509 <= 65535`).
   - Operadores puros de cicatriz (`tau_base == 0.0f && rank > 0u && gamma_scar != 0.0f`) DEVEM permanecer ativos em CPU, Metal e CUDA (`scar_op_is_active`).
   - Ao copiar `TB` em `scar_expand_e8_ternary_segmented`, mascarar sempre os bits residuais superiores do byte final quando `(rank & 3u) != 0u` (`scar_ternary_tail_mask`).
2. **Dimensionamento Exato de `xa_scratch` e `UVV mom_bytes` (Armadilhas Críticas `Onda 2`):**
   - **Armadilha `d_flow3d_ws` (`+ 2u` obrigatório):** `cuda_e8_ternary_gemm_fwd` usa `xa_scratch` com `max(4u, r_tot + 2u)` floats por linha porque os últimos 2 slots guardam `d_row_exp` e `d_row_zero`. Jamais dimensione `f3d_rs_cap` apenas como `max(4u, r_s)` — use sempre `scar_op_xa_scratch_per_row_floats(r_tot)` em todos os pontos de alocação (`3` sites em `uvv_titan_engine.cu`).
   - **Armadilha `hmom` em `vernier_bits != 4`:** O momento `d_mom_q` ocupa `rows * cols` bytes (`int8`) tanto em `UVV(8,16)` quanto em `L8` (`vernier_bits == 0`), e `rows * (cols >> 1)` (`int4`) exclusivamente quando `vernier_bits == 4`. Use sempre `scar_op_uvv_vor_bytes` e `scar_op_uvv_mom_bytes` (inclusive em testes como `Gate 10.9s`).
3. **`ATLS r_s == 0` com `ap_f16` Vivo, Consolidação Zero-Sync `V1`/`GoldenSlice`/`Behrens–Scharf` & Segurança `sm_120`:**
   - `cuda_uvv_step_local_tiled` recebe `__half* d_ap_f16` mutável; `ATLS` executa quando `vernier_bits != 0u` mesmo se `r_s == 0u`, alinhando e ortogonalizando `ap_f16` via `MGS2` Zero-Gaussiano após zerar `bp_f16` (`0.0-ULP` de invariância no cristal).
   - `d_cum_cov_blocks` + `has_v1_cov` consolidam `V1`, `GoldenSlice` (`SCAR_LID_GOLDEN_U_LANG`) e `Behrens–Scharf` (`SCAR_LID_BEHRENS_SCHARF`) em `do_heal_atls != 0` 100% Zero-Sync na GPU.
   - **Regra Blackwell `sm_120`:** Todo laço externo contendo `__syncthreads()` em `scar_calibrate_golden_slice_kernel`, `scar_calibrate_behrens_scharf_kernel` e nos kernels `ATLS ap_f16` DEVE carregar `#pragma unroll 1`.
4. **`Frontier Scouts` (`scar_shard_sample_frontier_batch`) & Contrato de Buffer `out_salience_opt[B]`:**
   - Seleciona o candidato de maior saliência `Tsallis-1.5` (sem `log()` nem Gaussianas) dentre `K in [1..16]` candidatos determinísticos por linha do batch (`--frontier-scouts <1..16>` fail-closed em `scar_train_main.cu`).
   - `out_salience_opt` recebe **`B` floats** (`out_salience_opt[0..B-1]`), nunca um único escalar `&float`.
5. **Validação Estrita `.sfield.scar v9` & Consistência de `lean_mode` Across CPU/Metal/CUDA/Expander:**
   - Exigir `expected_kind` exato em TODAS as 5 classes (`E8_CODES`, `TERN_PACKED`, `POLE_F32`, `BUF_F32`, `MOS_2BIT`) e rejeitar qualquer descritor opcional presente porém corrompido (`VALUE_POLE`, `BEHRENS_SCHARF`, `POINT3D_POLES`, `TRI_COMPASS`) mesmo em `lean_mode == 1`.
   - Rejeitar `MIX_W/F` órfãos em headers `SCAR_SFIELD_FLAG_LEAN_CORE`; permitir `V3-10` (`TRI_COMPASS_E8` com `rank == 0` e `TA/TB` dormentes de rank `hdr.scar_rank > 0`) apenas em inferência/treino (nunca no Expander), validando `kind/rows/cols/rank/bytes` de ambos os `TA/TB`.
   - Em runtime `lean_mode != 0u` (incluindo `cfg_override->lean_mode == 1` sobre cristal Titan, e proibindo `cfg_override->lean_mode == 0` sobre header Lean), desabilitar uniformemente `VALUE_POLE` (inclusive em `Ghost-Jump` CPU), `BEHRENS_SCHARF`, `TRI_COMPASS` e `MIX_W/F` sem vazamento nem double-free de VRAM.
   - Consolidar toda essa lógica de validação e dimensionamento na fonte única `scar_operator_core.h` / `scar_operator_core.c` (`libscar_codec`).

---

## 10. Onda 3 & `scar_operator_core` — Fonte Única DRY e Codec 2D `.scar v6` / `SZR6`

1. **Fonte Única DRY Cross-Target (`scar_math_2e_core.inc` + `scar_operator_core.{h,c}`):**
   - `scar_core_op_is_active` (e `msl_op_is_active` em `scar_infer_shaders.metal`) sanitiza `tau_base` e `gamma_scar` antes do teste `!= 0.0f` (`NaN -> 0`), garantindo semântica idêntica em C99, Apple Metal e CUDA (incluindo todos os 4 sites `flow_f/flow_w` em `scar_engine_cpu.c` e `k_e8_fwht64_ternary_gemm` no shader MSL).
   - `scar_equilibrate_amax_2e_f16` aplica `scar_core_abs_f32(scar_sanitize_f32(amax))` antes do escalonamento `* s1 * s2` (preservando a mantissa exata mesmo se chamado com valor negativo) e `scar_decode_equilibration_2e_f16` rejeita fail-closed FP16 negativo/zero/Inf/NaN ou `exp2` fora de `[-160, +130]`.
   - `scar_sfield_v9_validate_{f32_desc,e8_scar_op,mos_bank}` e `scar_op_{e8,ta,tb,uvv_vor,uvv_mom}_bytes` / `scar_op_xa_scratch_per_row_floats` / `scar_sfield_v9_max_descriptors` centralizam toda validação e dimensionamento em `libscar_codec`; no loader CUDA (`uvv_titan_engine.cu`), `req_aux` e `TRI_COMPASS` validam sempre contra `!hdr_lean` antes de aplicar `cfg_override->lean_mode == 1`.
2. **Fatoração 2D Equilibrada + Cicatriz Ternária `2-bit` (`scar_fit_2d_equilibrated_scar_f32` & `scar_eval_2d_ternary_scar_row_f32`):**
   - **Equilibração L1 por Coluna:** Em vez de normalizar por `col_amax` (que distorce `2:1` matrizes esparsas/mistas de posto baixo), usa a média L1 finita não-zero da coluna com piso `0.0625 * col_amax` (mantendo todo float finito `[1.4e-45f .. ±FLT_MAX]` dentro de `[-16.02, +16.02]` sem clipping, preservando `out_col_amax` intacto para tolerância de spikes).
   - **Seleção Conjunta de `gamma` + Refinamento Transacional ICM/ALS (2 sweeps):** Avalia pares assimétricos de limiar `(ti, tj) ∈ {0.20, 0.35, 0.50, 0.65, 0.80}^2` e `sgn ∈ {-1, +1}` pelo ganho exato `xs^2 / ss`, aplica até 2 sweeps fechados transacionais de ICM/ALS com rollback automático se `rerr >= cur_err` e compacta qualquer posto morto antes do empacotamento `2-bit` (`100%` Zero-Gaussiano).
   - **Segurança Numérica `FP64`:** `scar_eval_2d_ternary_scar_row_f32` retorna zeros puros (`+0.0f`) em `gamma_scar` não-finito/zero e faz clamp `FP64 -> FP32` em colunas não-nulas; o codec `.scar v6` 2D chama `scar_eval_2d_ternary_scar_row_f32(..., 1.0f, scar_row)` e multiplica `(double)scar_row[col] * (double)gamma_scar` em `FP64` antes da de-equilibração `col_mq * col_s1 * col_s2` (zero overflow intermediário mesmo em `gamma_scar = 2.0e38f, col_exp2 = -100`).
3. **Container 2D `.scar v6` (`SCAR_V6_FLAG_2D_SCAR = 0x10u`, `ScarV6Scar2DHeader`) & `SZR6` `ndim=2`:**
   - **1D 100% Bit-Idêntico:** Quando `SCAR_V6_FLAG_2D_SCAR == 0`, o layout legado de `64 B` permanece intacto. Em 2D (`128 B` de cabeçalhos: `64 B` v6 + `64 B` `SC2DSCAR`), `hdr.flags >> 16 == 0`, `hdr.global_scale_2e == 1.0f`, `hdr.max_rel_err >= 0.0f` e todos os offsets são `64B-aligned`.
   - **Portabilidade 32/64-bit & Lei 1:** Usar `SCAR_ALIGN64_U64` em somas `uint64_t` (`scar_v6_max_encoded[_2d]_bytes`), validar `orig_numel <= 0x7FFFFFFFu`, `num_blocks` em `uint64_t`, `deq64`/`ta64`/`tb64` contra `src_len` antes do cast para `size_t`, capar o bounce desalinhado 2D com `work_cap = min(dst_cap, worst)`, e verificar `spike.idx < numel` em 1D e 2D antes de `dst == NULL`.
   - **`SZR6` Fail-Closed:** `numel <= 1ULL << 34` consistente no encode e decode; `dst == NULL` retorna `{32,40} + raw_bytes` no fallback `SCAR_ZFLAG_RAW_CHUNK`; `scar_zarr3_decode_f32` exige `(zflags & ~(AUTH_V64 | RAW_CHUNK)) == 0 && (zflags & AUTH_V64) != 0` e, quando o corpo interno tiver `SCAR_V6_FLAG_2D_SCAR`, exige `ndim == 2 && inner_2d.rows == dim0 && inner_2d.cols == dim1`.
4. **CLI `scar-cli`, Build CMake & Diagnóstico macOS Headless:**
   - `parse_f32_nonneg` rejeita sinal líder `'-'`/`'+'` (bloqueando `--rel-err -1e-50` e `-0.0`); `CMakeLists.txt` declara `add_dependencies(test_c99_phase0 scar-cli)` para `Gate 11f`.
   - **Regra Operacional macOS Headless:** Jamais anexar `lldb` a binários instrumentados com `ASan` em shell não-interativo no macOS (`debugserver` trava indefinidamente em prompt TCC). Para diagnóstico local rápido (`< 1s`), compile um micro-harness C temporário linkado a `libscar_codec.dylib` ou rode diretamente `verify_native_gates.sh`.

---

## 11. Onda A / Etapa A1 — Contratos Soberanos DRY Cross-Target, `-0.0f` Lossy & CLI Fail-Closed

1. **Fonte Única Interna (`scar_codec_internal.h` & `scar_math_2e_core.inc`):**
   - `include/scar_codec_internal.h` centraliza **todos** os protótipos internos C ABI de `libscar_codec` (SIMD LUTs, `scar_write_all_fd` `EINTR`-safe, `.scar v6`, `scar_sfield_v9_verify_layout_bytes_ex`, `.stel`, `uscar_v2_refresh_bucket_duals`, `uscar_v2_build_bucket_centroids_e8`, binding do motor CPU). **Zero `extern` soltos** são permitidos em `native/`.
   - `include/scar_math_2e_core.inc` permanece 100% livre de `#include` e tipos C-only (injetado literalmente no JIT Metal); usa a macro `SCAR_M2E_SQRTF(x)` (`sqrtf(x)` em C/CUDA, `sqrt(x)` em MSL) para `scar_core_algebraic_sigmoid_f32` (`|sx| > 1e6f` guard), além de `scar_core_is_delimiter_byte` e `scar_core_unpack_ternary_elem`.
2. **Layout Único `SCache` $\mathcal{O}(1)$ (`ScarBusArenaLayout`, `on_device = {0, 1, 2}`):**
   - `scar_bus_state_compute_layout` e `scar_bus_state_bind_arena` em `scar_operator_core.{h,c}` servem CPU (`prefix_bytes = 0`, `on_device = 0`), Apple Metal (`prefix_bytes = sizeof(MetalBusArenaPrefix) == 64`, `on_device = 1`) e CUDA (`prefix_bytes = 0`, `on_device = 2`).
   - Todas as multiplicações (`db_b`, `dk_b`, `dw_b` *antes* de `scar_bus_mul_sz`/`scar_bus_mul3_sz`) são verificadas contra wrap 32-bit/64-bit; `biorth_buckets` canoniza `(raw_bbk > 0 && bs >= raw_bbk) ? raw_bbk : 1u` uniformemente em init e validate nos 3 alvos.
3. **Hardening de Containers (`-0.0f` Lossy, `SZR6` Universal, `v9_ex`, `USCARv2` & Bounded Gather):**
   - `SCAR_V6_FLAG_NEG_ZERO_MASK = 0x20u` adiciona o 3º plano de máscara `neg_zero_mask` em 1D e 2D `.scar v6` (`+0 B` quando ausente; `0` spikes gastos em `-0.0f` tanto em lossless quanto em lossy; validação Law-1 `(nzm & ~zm) == 0ULL`; unknown flag mask `0xFFC0u`).
   - `SZR6` aplica anti-bloat universal `SCAR_ZFLAG_RAW_CHUNK` em modos lossy e lossless (`v6_len == 0 || v6_len >= raw_bytes`), tornando `dst == NULL` (`{32,40}u + raw_bytes`) um teto universal exato.
   - `scar_sfield_v9_verify_layout_bytes_ex` retorna códigos granulares (`0, -5, -6, -7, -8, -9`) preservando 100% a precedência do loader Metal (`-5..-8` + validação de dimensões `-8` antes de `-9`).
   - `uscar_v2_refresh_bucket_duals` exige `dw > 0 && 1 <= cap <= 64` e `scar_isfinite_f32(biorth_lambda)`; em `scache_uscar_rrr.cu` (`sync_to_mmap`), atualizar `hdr.num_cartridges = meta_cursor` antes de chamar `uscar_v2_refresh_bucket_duals` garante que todos os cartuchos recém-cunhados estejam no intervalo válido. `uscar_v2_build_bucket_centroids_e8` impõe `1 <= num_buckets <= 16777216`, `8 <= d_world <= 65535` (`& 7 == 0`) e guarda contra overflow antes de dividir/alocar.
   - `scar_e8_blocks_gather_bounded_f32` zera blocos OOB (`blk < 0 || (uint64_t)blk >= (uint64_t)num_blocks`).
4. **CLI Único Law-10 (`scar_cli_args.h`):**
   - `scar_cli_parse_f32_nonneg` rejeita `NULL`, vazio, whitespace líder, `'-'`, `'+'`, hex floats (`0x`/`0X`), overflow e underflow total para zero (`errno == ERANGE && (!scar_isfinite_f32(v) || v == 0.0f)`), aceitando subnormais positivos (`1e-42`) e `0.0` exato. `scar_cli_parse_u32_mult64` valida `out_v != NULL` antes de delegar. Todos os 4 CLIs (`scar-cli`, `scar_lean`, `scar_train`, `scar_expand_isometric`) compartilham `scar_cli_args.h`.

---

## 12. Onda A / Etapa A2 — `ScarScratchArena` 64B `0-Malloc`, `SZR6` Zero-Bounce, SIMD D4/E8/Ternário & Biorth `2^E`

1. **`ScarScratchArena` 64B-Aligned Bump Allocator (`scar_api.h` & `scar_operator_core.c`):**
   - `scar_scratch_arena_init_external` exige `buf64 != NULL`, `((uintptr_t)buf64 & 63u) == 0u`, `cap_bytes > 0u` e `cap_bytes <= UINTPTR_MAX - (uintptr_t)buf64`.
   - `scar_scratch_arena_alloc64` valida fail-closed `((uintptr_t)arena->base & 63u) == 0u`, `(arena->used & 63u) == 0u` e `arena->used <= arena->cap`; `scar_scratch_arena_release` só aceita `mark <= arena->used && (mark & 63u) == 0u` (impedindo corrupção UBSan `-fsanitize=alignment` via marca desalinhada).
   - `scar_v6_2d_scratch_bytes` e `scar_fit_2d_scratch_bytes` contabilizam 1:1 todos os slabs `SCAR_ALIGN64` (`#if SIZE_MAX < UINT64_MAX` para Law 6 `-Wtype-limits`); `scar_v6_encode_2d_f32_with_arena`, `scar_v6_decode_f32_with_arena` e `scar_zarr3_encode_2d_f32_with_arena` restauram `arena_mark` em **todos** os caminhos de sucesso e erro (`0` heap allocs em steady-state).
2. **`SZR6` Zero-Bounce Direto (`scar_zarr3_codec.c`):**
   - Codifica diretamente em `dst + {32,40}u` com `v6_cap = min(avail, raw_bytes - 1u)`, eliminando `malloc(v6_worst)` e `memcpy` bounce; qualquer retorno `0u` ou `>= raw_bytes` cai no anti-bloat `RAW_CHUNK` sobrescrevendo `dst + {32,40}u` quando `raw_bytes <= avail` ou falhando fechado (`0u`) quando `raw_bytes > avail`.
3. **Quantizador Block-64 Unificado (`scar_quantize_block64_f32`), `scar_encode_d4_vec4` & Ternário SIMD (`scar_codec_simd.c`):**
   - **Proibição de `||x - u||^2` em FP32 (`scar_encode_d4_vec4`):** Nunca minimize `||x - u_c||^2` diretamente em FP32 (overflow em `>= 1.84e19f` e absorção ULP em `>= 2^27` colapsam vetores gigantes para vácuo `0x00`). Maximize `<xs, u_c> - g_scar_d4_half_n2[c]` (NEON/AVX2/Scalar FP32 para `amax <= 256.0f`; FP64 para `amax > 256.0f`).
   - **Invariante 0-ULP Encoder <-> Decoder (`scar_quantize_block64_f32`):** Pré-escalone em $2^E$ **antes** da `FWHT-64` linear quando `max_in < 1e-28f || max_in > 1e28f` com piso `1e-35f` sobre `rms`/`max_z` (eliminando qualquer zona morta `[1e-30f, 8e-30f]`). **Regra crítica:** reconstrua `out_rec` **estritamente a partir de `sc_opt` já arredondado/clampado** (exatamente como `scar_{e8,d4}_blocks_gather_bounded_f32`, com `post_scale` em `fabsf(sc_opt) > 1e35f`) — reconstruir a partir de `sc_eq_f` antes do arredondamento subnormal/clamp causa corrupção silenciosa em modo lossless (`max_rel_err == 0.0f`)!
   - **Laços Ternários 4-Wide sem Wrap `uint32_t`:** Use `const uint32_t c_vec = cols & ~3u; for (; c < c_vec; c += 4u)` e cauda `uint32_t rem = cols - c` em `scar_unpack_ternary_row_f32` e `scar_simd_add_scaled_ternary_row_f32`.
4. **Solver Biortogonal Equilibrado $2^E$ Único (`scar_biorth_refresh_duals_2e_f32` & Metal `msl_biorth_chol_trsm_generic`):**
   - Equilibra cada polo ativo por potência exata `2^{e_i}` (`e_norm = 0` para `||P_i||_2 ∈ [0.25, 8.0)` preservando 0-ULP na esfera unitária; `||Q_i||_2 ∈ [1, 2)` fora da faixa), retorna `L_P = D L_Q` (`chol_stride >= m` com zeramento de colunas residuais), `P_tilde = D^{-1} Y` e `self_gains = <2^{-e_i} P_i, 2^{+e_i} P_tilde_i>` em `FP64` (notando que subnormais `1e-42f` cujo dual real `~4e+41 > FLT_MAX` clampam de forma finita para `FLT_MAX`). Compartilhado por `scar_uscar_v2.c` (`cap <= 64`) e `scar_engine_cpu.c` (`bio_chol_scratch = (spb*spb + 2*spb) * sizeof(double)` para `spb > 64`), com `msl_biorth_chol_trsm_generic` unificando `threadgroup`/`device` no shader Metal.

---

## 13. Contratos da Onda A / Etapa A3 — `SC2DSCAR v3` Bilateral Ruiz, `gamma_ranks` por Posto & Decodificação Universal `v1/v2/v3`

1. **Harmonização Binária `SC2DSCAR v1 / v2 / v3` (`scar_containers.h`, `scar_container.c`):**
   - `ScarV6Scar2DHeader` (`64B` estático) preserva `uint32_t reserved[6]` intacto para zero colisão com `version2d == 2u` (propriedade canônica de `scar_scientific_2d.c`, `scar_scientific_metal.mm` e `scar_scientific_cuda.cu`).
   - Core lossless+lossy bilateral emite **`version2d == 3u`** usando os slots nomeados `SCAR_V6_2D_V3_ROW_DEQ_IDX = 0u` (`row_deq_off`), `SCAR_V6_2D_V3_GAMMA_OFF_IDX = 1u` (`gamma_off`), `SCAR_V6_2D_V3_PADDED_COLS_IDX = 2u` (`padded_cols`), exigindo `reserved[3..5] == 0u`.
   - `scar_v6_decode_f32_with_arena` é o decodificador universal `v1 / v2 / v3`: valida `magic`/`version`/`hdr_crc32`/`(hdr.flags & 0xFFC0u) == 0u`/`codec_mode <= 1u`/`(hdr.flags >> 16) == 0u`/`global_scale_2e == 1.0f`, despacha `version2d == 2u` diretamente para `scar_sci2d_decode_from_buf`, e valida `v1`/`v3` na ordem estrita da Lei 1 com até **11 intervalos** em `scar_spans64_verify_disjoint` antes de `payload_crc32` e validação de escalas, máscaras `nzm & ~zm`, lanes de padding (`(zm & pad_mask) == pad_mask`, `(nm & pad_mask) == 0`, `(nzm & pad_mask) == 0`), `col_deq`/`row_deq`, `gamma_ranks[k] > 0.0f` finito com igualdade bit-a-bit `h2d.gamma_scar == gamma_ranks[0]`, matrizes `TA/TB` 2-bit e índices de spikes `< numel` estritamente **antes** do retorno `dst == NULL`.
2. **Fatorador Bilateral Ruiz + `gamma_ranks` por Posto (`scar_operator_core.c` — Imune a `NAT-01` & `NAT-02`):**
   - `scar_fit_2d_bilateral_scar_f32_with_arena`: Passo 1 equilibração por coluna (`L1 + 0.0625 * col_amax`); Passo 2 equilibração de linhas de Ruiz com banda morta de identidade exata `[0.25, 4.0]` (`row_f16 = 0x3C00, row_exp2 = 0`, distorção zero em matrizes balanceadas); escalonamento forward combinado `ldexp((double)v, -(rexp + cexp)) / (rmq * cmq)` imune a overflow/underflow em `[2^-149, FLT_MAX]`; extração ternária deflacionada por posto + refinamento cíclico transacional `ALS/ICM` de 2 varreduras sem buffers `numel` extras.
   - **Invariante Anti-Apagamento de Posto & Zero Deriva:** Todos os limiares de corte usam o mesmo literal `float` (`1e-7f`) em extração, ALS e compactação — **nunca** misturar `1e-7` (`double`) com `1e-7f` (`float`, pois `(double)1e-7f > 1e-7`)! Após compactação e ordenação decrescente de `gamma_ranks`, `out_residual_eq` é sempre recomputado em `FP64` a partir de `x_eq` e dos fatores finais ordenados (reutilizando `v_vec`, zero deriva e zero apagamento silencioso de posto).
   - **Guarda Cumulativa `FP64` na API Pública (`scar_eval_2d_ternary_scar_row_ranks_f32`):** O disparo do caminho `FP64` testa `!scar_isfinite_f32(gk)` ou a soma cumulativa `sum_abs_g += fabs((double)gk) > 1.0e37` (nunca apenas `fabsf(gk) > 1e36f` elemento a elemento, prevenindo `+Inf`/`NaN` quando `eff_rank > 340`).
3. **Blocos-64 Confinados por Linha, Referência Local Acoplada & Consistência de Tamanho (`scar_container.c`):**
   - `scar_v6_2d_v3_padded_cols(rows, cols)` ativa blocos confinados por linha `((cols + 63u) & ~63u)` quando `cols >= 16u && (cols & 63u) != 0u && rows * padded_cols <= 0x7FFFFFFF`, eliminando vazamento de faixa dinâmica entre linhas (`1e+6` vs `1e-12`/`1e-18`) sem inflar matrizes estreitas (`cols < 16` -> `padded_cols == 0` plano).
   - Quando uma linha possui equilibração bilateral não-identidade, o critério de spike relativo acopla a referência local exata `local_ref = ldexp(row_mq * col_mq, row_exp2 + col_exp2)` (`elem_ref = min(col_ref, max(|orig|, local_ref))`), evitando inflação por `col_amax / col_scale`.
   - `scar_v6_encode_2d_f32_with_arena` exige `spikes_off <= UINT32_MAX` e `total_bytes <= work_cap` (sem rejeitar `total_bytes > UINT32_MAX`, consistente com `scar_v6_max_encoded_2d_bytes`, 1D `.scar v6` e o decoder).
4. **Inspeção Unificada `scar-cli info` (`scar_cli.c`):**
   - Suporta `mv.byte_len >= 32u` para `SZR6 v1 (<f4)` e `>= 64u` para `SCARv6` (1D & 2D `v1/v2/v3`), `SCARNDv1`, `SZR6 v2` (`ScarZarr3NdHeaderV2`), `SCARFDv9`, `USCARv2`, `SCSHARD1` e `SCARTEL1`.
   - `verify_szr6_v2_info` mantém paridade 100% Lei 1 / Lei 6 com `scar_zarr3_nd_decode_strided`: `max_n = min(is_complex ? UINT32_MAX/2 : UINT32_MAX, UINT32_MAX/esz)`, `f_count64 <= (SIZE_MAX - 65536u - 63u) / sizeof(float)`, compatibilidade `EXACT_ELEM_U64`/`F64_PATCH` vs `is_int`, validação por entrada da tabela de patches (`pad0 == 0`, `elem_idx < f_count`, estritamente crescente), rejeição de `patch_len == 0 && patch_crc32 != 0` em chunks não-raw, e paridade exata `dec_n == f_count` do container interno (`SCARNDv1` ou `SC2DSCAR v2`).

---

## 14. Lições Consolidadas do Scientific `ScarCodec` (`MIG-01..06`) & `Physics Lab` (`MIG-07`)

Regras permanentes extraídas das 3 etapas certificadas (`13` arquivos nativos integrados em `Makefile`, `CMakeLists.txt`, `Makefile.physics` sem `sed` e `verify_native_gates.sh` com `8/8` `.cu` e `15/15` gates científicos / `32.881` asserções):

1. **Sentinela Exclusiva Gate G0 vs. Cicatriz Ativa de Resíduo Zero (`C4 / BUG-01`):** Em `SC2DSCAR v2`, `SCAR_SCI2D_G0_SCALE_SENTINEL = -1.0f` codifica exclusivamente bloco Gate G0 todo-zero, enquanto `block_scales[blk] == +0.0f` indica resíduo `E8`/`D4` nulo com cicatriz ternária `TA * TB` ativa (que DEVE ser avaliada). `scar_block_view_v6_bind` aceita apenas `s >= 0.0f || s == -1.0f` e exige `(hdr.flags & SCAR_V6_FLAG_2D_SCAR) != 0u && (hdr.flags & ~0x003Fu) == 0u && hdr.global_scale_2e == 1.0f`.
2. **Desescalonamento Bilateral Ruiz Imune a `FLT_MAX` (`BUG-02`):** Nunca multiplicar sequencialmente quatro potências separadas (`ris1 * cis1 * ris2 * cis2`). Somar expoentes inteiros primeiro (`tot_e = (int)re + (int)ce`) em `FP64` (`ldexp` / `scar_pow2_exact_f64` + clamp finito) em C11/CUDA, e usar divisão balanceada de 3 partes (`e1 + e2 + e3`) + clamp finito no shader Apple Metal MSL (sem `FP64`).
3. **Codebook `D4 VQ4` 100% Simétrico em Reflexão e Permutação:** `scar_sci_build_default_d4_lut` (`249` pontos simétricos incluindo cascas internas finas `0.5`/`0.707` + vácuo `0x00`) e `scar_sci_build_default_signs64` são a fonte única DRY compartilhada por C11, Apple Metal e CUDA.
4. **Lei 1 em 2 Fases, Armadilha de Ponteiro Tipado no Clang `-fsanitize=alignment` & `R1/R2/R3`:**
   - Validar `scar_spans64_verify_disjoint` antes do payload; verificar CSR `row_col_idx < cols` estritamente crescente, prefixos POPCNT + bits de cauda zero em 64-bit, `SCAR_ND_MAX_D0 = 2048u`, `patch_len == 0 => patch_crc32 == 0` em `SZR6 v2` não-raw, `R1` (`numel64/num_blocks <= UINT32_MAX` e `#if SIZE_MAX < UINT64_MAX`), `R2` (`emap` em `FP64` + `INFINITY` para qualquer não-finito) e `R3` (piso `DBL_MIN` em `ldexp(abs_tolerance, -exp2_d)`).
   - **Armadilha Clang `-fsanitize=alignment`:** Passar um ponteiro tipado desalinhado (`const float*`) a `memcpy` dispara UBSan *antes* da conversão para `const void*`; todos os leitores de buffers potencialmente desalinhados devem operar em `const uint8_t*` / `const void*` (`scar_ld_*`, `nd_ld_*`, `zarr_ld_patch`).
   - Sempre definir `_POSIX_C_SOURCE 200809L` antes dos `#include` em toda TU C11 que chama `posix_memalign` (portabilidade Linux `glibc`/`musl` com `-std=c11 -Werror`) e configurar `WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}` no CTest de `test_scar_scientific_adversarial`.
5. **Segurança Real de Zero-Copy Metal e Zero-Sync CUDA 80GB:**
   - **Apple Metal (`scar_scientific_metal.mm`):** `newBufferWithBytesNoCopy:` só é seguro quando `base_ptr` é alinhado à página **E** (`is_mmap_page_backed == 1` via `scar_block_view_v6_bind_mmap` ou `byte_len % vm_page_size == 0`), com inicialização `dispatch_once` e verificação de `maxBufferLength`.
   - **CUDA 80GB (`scar_scientific_cuda.cu`):** Exigir `d_blob_base` explícito (jamais assumir ponteiro `mmap` host como device), usar cache per-device protegido por `std::mutex` + LUTs host `static` (zero stack UAF em `cudaMemcpyAsync`) + `cudaEventRecord`/`cudaStreamWaitEvent` 100% Zero-Sync, loops grid-stride com `__syncthreads()` uniformes e projeção oblíqua 2-pass `O(D * R)` segura para `in == out`.
6. **Estatística Online `hypot`-Welford & `hypot`-EWMA Sem Elevar ao Quadrado:**
   - Rastrear diretamente o desvio-padrão via $\sqrt{M_{2,k}} = \operatorname{hypot}(\sqrt{M_{2,k-1}}, \sqrt{(k-1)/k}\,|\delta|)$ e $\sigma_{\text{next}} = \operatorname{hypot}(\sqrt{1-\alpha}\,\sigma_{\text{prev}}, \sqrt{\alpha}\,|d|)$ com piso por canal `eps_c = fmax(nom_ref * 1e-12, DBL_MIN)` calculado exclusivamente sobre o estado nominal calmo — equivariância exata de `1e-300` a `DBL_MAX` sem underflow/overflow quadrático nem cegueira entre canais `1e+6` vs `1e-12`.
7. **Recall Biortogonal Equilibrado $2^E$ com Gram Adimensional Unitária (`ScarPhysicalSCacheO1`):**
   - Normalizar cada slot em $2^E$ (`frexp`/`ldexp`) nos canais observados antes de montar $\hat{G}_{ij}$ ($\hat{G}_{ii} = 1.0$), resolver Cholesky com ridge `biorth_lambda` e piso relativo `max(DBL_MIN, 1e-12 * max_diag)` e desescalar canais ocultos via `ldexp(mant, e_q - obs_exp[i] + slot_exp2[m_i])` — preserva sinais LIGO `1e-19` e slots mistos `1e+20`/`1e-20` (`cos > 0.99`).
8. **Fusão Grassmanniana com Alinhamento de Sinal, Cap `0x3BFF` & Drenagem `.uscar v2` Somente em Evicção Real:**
   - Alinhar sinal `sgn = (best_dot < 0) ? -1.0 : 1.0` na mistura convexa `(1 - alpha) * old + alpha * (sgn * v)`; aplicar cap `0x3BFF` quando `exp_i == 1024` (impede `DBL_MAX -> +Inf`), limitar `mask_comp` via `fmin(C / n_obs, 4.0)`, rastrear ocupação por `slot_hits[m] > 0` (liberando timestamps negativos e `INT64_MAX`), e drenar para `.uscar v2` via RRR **somente** em evicção real (`surprise >= min_surp`).
9. **Projeção Oblíqua `Behrens–Scharf` Multi-Posto (Jacobi Bilateral) & `AUTO` Fail-Closed:**
   - Autodecompor $M_0 = (P_{\perp S} U_{\text{cand}})^T (P_{\perp S} U_{\text{cand}})$ via Jacobi simétrico bilateral, descartar modos com $\sqrt{\lambda_m} < \text{min\_sin\_theta}$ (piso `>= 1e-3f`), e garantir $\|P_{\text{BS}}\|_2^2 \le 1/\sin^2\theta_{\min}$ para qualquer posto.
   - `SCAR_PROJ_MODE_AUTO` roteia de forma fail-closed para **Branch C (OSP em $U_S^\perp$)** exigindo `eff_bulk = min(free_dims, num_frames) >= 2` e gate de poeira `FP32` por linha `(16 * FLT_EPSILON)^2 * eq_n2`, reservando Branch B (`Behrens–Scharf`) exclusivamente para `SCAR_PROJ_MODE_OBLIQUE_SIGNAL_FREE`.
10. **Validação de Calibrações Físicas no Tipo de Destino (`float`), Não Apenas em `double`:**
    - Checar `isfinite(gf)`, `isfinite(1.0f / gf)` e faixa total `32768.0 * |g| + |ov|` no tipo `float` estreitado (bloqueando `1e-100 -> 0.0f -> +Inf` e `1e40 -> +Inf`), usar tolerância relativa `tol = 1e-6 * fabs(missing_val)` para `_FillValue`/`BLANK` e mediana imune a overflow `0.5 * a + 0.5 * b`.
11. **Refresh Dirigido a Subtração Dominante em Somas Deslizantes (`STA/LTA`):**
    - Guardar `prev_sum` e recomputar a janela imediatamente sempre que `old_e >= 0.25 * prev_sum` ou `lta_sum < sta_sum` — mantém custo amortizado $\mathcal{O}(1)$ e elimina tempestades de `FLT_MAX` no instante exato em que choques `1e10` saem da janela (`sum - old == 0.0`).
12. **Parsers Binários Zero-Dep Fail-Closed 64-Bit & Scanner RFC 8259 Anti-Traversal:**
    - Validar todos os offsets/tamanhos em 64-bit **antes** de `malloc`, usar `switch(bitpix)` (nunca `abs(INT_MIN)`), validar `rec_bytes > 0` em `EDF n_records == -1`, acumular timestamps WFDB em `int64_t`, impor comprimento exato de EOCD + teto `uncomp_sz` anti-zip-bomb no PKZIP e rejeitar `..`, `/` e `\0` em manifestos JSON RFC 8259.
13. **Honestidade Epistêmica de Telemetria em Benchmarks:**
    - Expor sempre `linf_x` ao lado de `linf_raw_bypass` em todo ensaio `abs_tolerance > 0`, manter derivações físicas puras por linha (`MIT-BIH [2030 x 640]`), e medir `delta_bytes = sc.total_allocated_bytes - bytes_before` em tempo de execução (jamais literais em `printf`).

---

## 15. Invariantes Anti-Regressão da Auditoria M7 (Conformidade Estrita & DRY)

1. **Zero Fita $\mathcal{O}(M \cdot B \cdot T)$ em Macro-Ciclos:** O workspace de `scar_titan_cuda_train_step_no_grad` (`uvv_titan_engine.cu`) e `scar_lean_cpu_train_step_no_grad` (`scar_lean_cpu.c`) DEVE escalar em $\mathcal{O}(1)$ em relação a `num_cycles` (`M`), recomputando geradores/MoS de `FLOW_W` e `FLOW_F` on-the-fly a partir dos estados `(phf, phw)` invertidos por `-dt` e atualizando os pesos do ciclo `m` logo após o pullback de entrada do próprio ciclo.
2. **Zero `cudaMallocAsync` em Regime Permanente:** `cuda_scache_bus_full_fwd_bwd` (`scache_uscar_rrr.cu`) e `scar_run_atls_pass_internal` (`e8_substrate.cu`) DEVEM fatiar arenas pré-alocadas (`0` chamadas de alocador por passo de treino ou passo `do_heal_atls`).
3. **Zero Atalho `d_world -> d_key` (`h_world[k % dw]`) no `Ghost-Jump` de GPU:** Metal (`scar_metal_speculative_ghost_jump`) e CUDA (`scar_titan_cuda_speculative_ghost_jump`) DEVEM projetar `[h_form | h_world]` via `BUS_QKV_E8 + 2-bit` (+ `Behrens–Scharf` em modo Titan) para o espaço real `d_key` antes de consultar `w_fast`, `SlidingRing` e `BiorthogonalDualWheel`, dentro de um único command buffer/stream (Zero-Sync), preenchendo `VirtualGhostJumpDelta` sempre que `gj->delta_arena != NULL`.
4. **Covariância em `d_key` e Adjuntos Analíticos por Passo em `Behrens–Scharf` & `GoldenSlice`:** `Behrens–Scharf [16, dk]` DEVE calibrar sobre covariância de chaves em `d_key` (jamais `bus_qkv.d_cov_blocks` de entrada `[df+dw]`), e ambos os projetores DEVEM receber gradientes analíticos da perda a cada passo de treino (passo Stiefel + `MGS2` em `GoldenSlice` e `u_jam`; norma limitada em `u_tilde`).
5. **Invariância do Cristal-Alvo `POINT3D_POLES::dirs3 [16, 3]` + Proteção `V1`:** Os 48 floats `dirs3 [16, 3]` constituem o reticulado-alvo fixo em $S^2$ da distância Chamfer-OT — **jamais** aplicar descida de gradiente em `dirs3` (causa colapso de modo trivial para um ponto). Apenas os polos semânticos `[16, dw]` treinam, protegidos por subespaço nulo Kalman Block-64 `V1`.
6. **Fechamento Completo de `ScarPhysicalSCacheO1` & `d_blob_base` Explícito em CUDA:** Evicções drenadas para `.uscar v2` DEVEM ser recuperáveis em `scar_phys_scache_recall_partial*_f32` (`0` malloc, `delta_bytes == 0`), o ramo `!biorthogonal` DEVE usar ressonância canônica `Tsallis-1.5` / `scar_c1_cap_resonance` com abstenção epistêmica `0x00` fora do cone (jamais `asim^3`), e `scar_cuda_sci2d_gather_blocks_async` DEVE falhar fechado (`return -1`) quando `d_blob_base == NULL` ou desalinhado a 8 bytes (jamais recorrer a `view->base_ptr` de host).
7. **`scar_rank >= 1` Obrigatório em `.sfield.scar v9`, Exportação `best` + `final` e Telemetria `G0/S1/S2`:** Construtores, promotores e CLIs de `.sfield.scar v9` DEVEM exigir `scar_rank >= 1` (mantendo retrocompatibilidade de *leitura* para artefatos pré-Onda A como `scar_titan_d1024_autogrow.sfield.scar` e para `eff_rank == 0` em 2D `.scar v6`); o treino CUDA (`scar_train` / `auto_grow`) DEVE exportar tanto `best` quanto `final` (com seleção `loss_tsallis_cap >= 0.0f` incluindo mínimo exato `0.0f` e exportação atômica via temp-file dinâmico `O_CREAT|O_EXCL` + `fsync` + `rename`); e `ScarCanonicalEvalReport` DEVE reportar `G0/S1/S2` e hits dinâmicos `.uscar v2`.
8. **Stride por Fluxo (`df != dw`), `o_act_hy` (`max(df, dw, db)`) & `Ghost-Jump` Livre de WAR-Race (`has_prev_key == 0`):**
   - Em CUDA `Ghost-Jump`, `scar_gj_scache_ro_dkey_kernel` e `scar_gj_pack_flow_cond_kernel` DEVEM indexar linhas de `d_cond` pelo stride exato do fluxo (`in_ff_padded` / `in_padded`, jamais `max_in_flow`), e `o_act_hy` em `scar_titan_cuda_train_step_no_grad` DEVE usar `max_d_hy = max(max(df, dw), db)` para evitar invasão sobre `o_act_hc` quando `db > max(df, dw)`.
   - Em Metal (`k_gj_scache_ro_dkey`) e CUDA (`scar_gj_scache_ro_dkey_kernel`), ler `const uint has_kp = d_virt_has_kp[row];` **antes** do ramo `if (has_kp != 0u)` e escrever `if (tid == 0 && has_kp == 0u) d_virt_has_kp[row] = 1u;` **somente após** a convergência da barreira (`threadgroup_barrier` / `__syncthreads()`), eliminando deadlock de barreira não-uniforme em estado fresco `has_prev_key == 0`.
   - Em todos os 3 backends (`scar_engine_cpu.c`, `scar_metal_infer.mm`, `uvv_titan_engine.cu`), validar `GhostArenaHeader` fail-closed antes de qualquer acesso: `max_branches in [1,64]`, `horizon_steps in [1,32]`, `d_cap >= max(df,dw,db,dk,G)`, `slab_off >= sizeof(Header)`, alinhamento `4B` em todos os slabs `float*`, tamanhos sem overflow (incl. `off_work_f32` em CPU) e disjunção global via `scar_spans64_verify_disjoint` (9 spans GPU / 10 spans CPU).
9. **Autenticação Completa de `.uscar v2` Antes do Passo 1, Evicção `> FLT_MAX` & Clamp `ldexp` (`scar_scientific_scache_proj.c`):**
   - `scar_sc2_validate_uscar_slot` DEVE validar, antes do Passo 1 e Passo 2 (0 assimetria entre passos), flags ativas, `1 <= r_eff <= max_rank`, `horizon_kappa` finito, alinhamento `4B`, limites 64-bit sem overflow, disjunção 5-span (`header/meta/pole/A/B`), `slot_crc32` encadeado exato e **finitude de todos os floats de `pole`, `A` e `B`** (sem fallback silencioso para `pole_off`).
   - Em `scar_phys_scache_ingest_f64`, rastrear `y_overflow` (`!isfinite || fabs > FLT_MAX`) para recuar à direção unitária `2^E` `q_f` em evicções extremas (`1e+200`); no recall/blend, saturar contribuições `ldexp` em `[-1e150, +1e150]` evitando `(+Inf)+(-Inf)=NaN`.
10. **MGS2 `2^E` Proporcional (`D <= 65472`), Stiefel Sem Aliasing, Cossenos Subnormais & `--resume` Blindado:**
    - `scar_dev_coop128_mgs2_row_orthonormalize_f32` DEVE pré-equilibrar cada linha em `2^E` para `[-2,+2]`, acumular `init_n2` e disparar o fallback determinístico multi-candidato `cand = 0..l` sob `tot <= max(1e-12, 1e-12 * init_n2)` (imune a fantasmas `float32` até `D = 65472`, `±FLT_MAX` e `1e-42f`); `scar_lean_cpu.c` Stage 8d DEVE projetar todas as 8 linhas tangentes contra `u_gs` pré-passo imutável antes de mutar (2 passos, zero aliasing) com norma `2^E`.
    - `scar_safe_state_cos_f32` (CPU `FP64`), `msl_safe_state_cos_{serial,tg,dev}` + `hp_amax > 0.0f` (Metal `2^E`) e CUDA Ghost-Jump (`> 1e-300`) DEVEM normalizar cossenos sub-unit (`1e-5f`) e subnormais (`1e-42f`) sem atalho `kn2 <= 4.0`.
    - Em `scar_train_main.cu`, `--resume` DEVE validar `scar_sfield_v9_verify_layout_bytes_ex` + `rh.desc_offset >= 64 && (rh.desc_offset & 7) == 0` + `rh.num_cycles in [1, SCAR_MAX_MACRO_CYCLES]` antes de `.stel`, rejeitar flags arquiteturais/auto-grow conflitantes (incl. `--base-rank`/`--mos-rank`/`--mos-topk`), e aplicar `scar_paths_may_alias` com resolução `lstat`/`readlink` de até 16 saltos contra symlinks pendentes.
    - `cuda_scache_bus_workspace_floats` (`scache_uscar_rrr.cu`) DEVE canonizar `biorth_buckets == 0 -> n_bkts = 1` em simetria com `cuda_scache_bus_full_fwd_bwd` para fatiar `tmp_bio_chol` na arena (`0` `cudaMallocAsync`), e `scar_titan_cuda_set_plasticity_gear` DEVE garantir `d_atls_ws` ainda na Fase 1 antes de mutar `eng->cfg`.
    - Todos os builds (`Makefile`, `CMakeLists.txt`, `Makefile.physics`, `verify_native_gates.sh`) DEVEM aplicar `-ffp-contract=off -Wall -Wextra -Wno-unused-parameter -Werror` inclusive em `.mm`, com `add_dependencies(test_scar_lean_native scar_lean_cpu)` e Gate 3 varrendo `include/ src/ tools/ tests/`.

---

## 16. Contratos DRY, Endurecimento Científico e Invariantes FTZ/Law-6 da Etapa M7-2 (`CHG-01..05`, `TRAP-01..04`, `AUD-01`, `DRY-01`)

1. **`SCAR_V6_FLAG_RAW_BYPASS = 0x40u` (1D & 2D v3 Somente) e Exact-Length Law-1:**
   - Anti-bloat `RAW_BYPASS` em `.scar v6` 1D (`scar_v6_encode_f32_with_arena`, 0-malloc) e 2D `SC2DSCAR v3` usa `SCAR_V6_FLAG_RAW_BYPASS = 0x40u`, enquanto `SC2DSCAR v2` mantém estritamente `(hdr.flags & ~0x003Fu) == 0u` (usando `SCAR_SCI2D_SUBFLAG_RAW_BYPASS = 0x0001u`).
   - Todos os 3 validadores `RAW_BYPASS` (`scar_container.c:scar_v6_decode_f32_with_arena`, `scar_scientific_2d.c:scar_block_view_v6_bind`, `scar_scientific_nd_zarr.c:scar_nd_bind_view`) DEVEM exigir comprimento alinhado **exato** (`SCAR_ALIGN64_U64(raw_bytes) == byte_len - data_off`, rejeitando trailing garbage) e todos os offsets/campos não usados zerados (`scales/masks/spikes/deq/ta/tb/u_spec/zfiber/spikes3d == 0`).
2. **Paridade 0-ULP Pós-Butterfly (`CHG-05`) & Imunidade a Hardware FTZ em Apple Silicon Metal:**
   - `scar_quantize_block64_custom_f32` (`scar_codec_internal.h` / `scar_codec_simd.c`) aceita `int post_scale_rec`: `scar_quantize_block64_f32` passa `0` (paridade 0-ULP com `.scar v6` legado), enquanto `scar_scientific_2d.c:scar_quantize_one_block64` passa `1` (reconstruindo `FWHT-64(u_hat) -> * signs64 -> * sc_opt` com split `2^{-10}/2^{+10}` acima de `1e35f` e `scar_sanitize_f32`), eliminando violações de `L_inf abs_tolerance` em blocos subnormais (`2e-44f`) e extremos (`1.5e38f`).
   - **Armadilha Apple Silicon GPU FTZ:** GPUs Apple Metal flutuam subnormais para `0.0f` em instruções ALU/FCMP mesmo sob `MTLMathModeSafe`. Em `scar_infer_shaders.metal`, `scar_metal_sci2d_gather_kernel` DEVE ler `bs_raw` e `gammas_u[k]` como `uint`, decompor via `msl_frexp_ieee_bits` (puro inteiro `clz`), acumular `(lat, sc)` em espaço normalizado `(mantissa in ±[0.5, 1.0), exp2)` via `msl_add_scaled_2e_f32`, aplicar guarda pré-escala `2^{-6}` / `kMaxPre8 = 0x1.fffffep+124f` em `msl_fwht64_tg`, e reconstruir saídas normais/subnormais bit-a-bit (round-to-nearest-even) em `msl_unscale_bilateral_2e_f32`.
   - Em CUDA (`scar_scientific_cuda.cu`), `cuda_unscale_bilateral_2e` recebe `double eq_v` sem corte `-155` (exato em `[-1022, +1023]`), acumula `double sc_v` com `gammas[k]` sanitizado e sanitiza `u_tilde_j`/`u_j` e `eff_rank == 0` in-place no projetor oblíquo.
3. **`CHG-01` Ruiz FP64 Adaptativo, `SZR6 v2` Multi-Década `F64_PATCH` & Clamping `DBL_MAX`:**
   - `scar_scientific_2d.c` preserva Ruiz FP64 Row-first nos campos astrofísicos/normais e comuta para Column-first FP64 somente sob `col_spread > 1.0e35 && col_spread > row_spread` (resolvendo colunas 46-décadas `1e-20f / 1e+26f` sem degradar row-strips Spitzer/ROSAT/LIGO).
   - `scar_scientific_nd_zarr.c` usa `scar_ldexp_f32_to_f64_finite_safe` no encode e decode (impedindo `DBL_MAX -> (float)1.0f -> ldexp(1.0, 1024) = +Inf`), executa o passe `SCAR_ZND_FLAG_F64_PATCH` para `F64`/`C128` sempre que `!exact_lossless && (wide_f64_span || abs_tolerance > 0 || max_rel_err > 0)` (preservando `1e+85`, `-1e-150`, `-0.0`, `±Inf`, `NaN` e `abs_tolerance = 1e-10`), e centraliza toda validação Law-1 em `scar_zarr3_nd_verify_v2_bytes` (chamada antes de retornar `numel` em `dst == NULL`, em `scar_zarr3_nd_decode_strided` e em `scar_cli.c`, validando `shape` interno de `SCARNDv1` e `(rows, cols)` de `SC2DSCAR v2`).
4. **Fonte Única DRY Core/Scientific, Proteção `NaN`/`FLT_MAX`/`DBL_MAX` & Zero `.local` em CUDA:**
   - `scar_extract_2d_deflated_ternary_ranks_f32` (`scar_operator_core.c`) unifica `SC2DSCAR v3` (mascarado) e `SC2DSCAR v2` (denso SIMD 16-passos + 2-sweep 1D ALS com corte `gain_k > 1e-12 * base_energy`), roteando automaticamente entradas com `has_nonfinite` ou `max_abs_fit > 1e15f` para o caminho FP64 mascarado e clampando todas as escritas de resíduo com `scar_clamp_f64_to_f32`.
   - `scar_sym_jacobi_eig_f64` (`scar_codec_simd.c`) guarda `ns > (SIZE_MAX / sizeof(double)) / ns` e usa `0.5 * aij + 0.5 * aji` (zero overflow acima de `DBL_MAX / 2`); `scar_spd_cholesky_solve_f64` unifica `scar_uscar_v2.c` e `scar_scientific_scache_proj.c`; `scar_d4_blocks_gather_bounded_f32` é API pública (`scar_api.h`); `scar_encode_world_prompt_f32` unifica CPU/Lean/Metal; `ScarBlockViewV6` e `ScarNDMmapView` armazenam exclusivamente `const uint8_t*` + getters `memcpy` (`CHG-03`).
   - Em `native/src/cuda/scache_uscar_rrr.cu`, o solver biortogonal `2^E` (`B * (spb^2 + 129*spb)` doubles) elimina `double y_loc[64]` `.local` (Lei 6) via `__shared__ double s_bio_y[64 * 16]` (`~40.3 KiB <= 48 KiB` SMEM, stride-16 livre de conflitos de banco), remove `__restrict__` em `(rhs_mat, dst_mat)` para chamadas in-place `(gb_duals, gb_duals)` e usa `uint64_t num_pairs` + indexação `(size_t)`.
   - `Makefile.physics` compila AOT `$(BUILD)/scar.metallib` e `$(BUILD_SAN)/scar.metallib` isolados (com `else rm -f` contra stale), `scar_scientific_metal.mm` elimina o JIT `kSci2DGatherMSL` e expõe `scar_metal_oblique_proj_apply_zerocopy` AOT, e `scar-physics-bench` emite exclusivamente `.txt` determinístico + `.stel` `SCARTEL1` (zero JSON).

---

## 17. Contratos de Clean-Clone CI, Git LFS, `libstdc++` CUDA Stub & Colab Runner (Etapa M7-3)

1. **GitHub Actions Sovereign CI (`macos-15` + `ubuntu-latest`, Zero Python):**
   - `.github/workflows/native_ci.yml` utiliza `macos-15` (`macos-14` aposentado em Nov/2026) e `ubuntu-latest` com `lfs: false` e `shell: zsh -euo pipefail {0}`.
   - Toda verificação `otool -L` (8 binários macOS) e `ldd` (6 binários Linux) DEVE validar `[[ -f "${bin}" ]]`, capturar a saída em variável (`out="$(...)"`), checar `'not found'` no `ldd` e aplicar allowlist estrita (não apenas blocklist).
2. **Testes Clean-Clone com `lfs: false` / `GIT_LFS_SKIP_SMUDGE=1` e Corpus Bruto Gitignored:**
   - Testes opcionais sobre artefatos `.sfield.scar` rastreados em Git LFS (`test_c99_phase0.c` `Gate 10d`, `test_metal_phase1.mm` `Gate 17D`) DEVEM ler os primeiros 42 bytes e pular **exclusivamente** quando o cabeçalho for exatamente `"version https://git-lfs.github.com/spec/v1"`, permanecendo fail-closed para arquivos corrompidos reais.
   - `T12` e `T15-5` em `test_scar_scientific_adversarial.c` e `verify_native_gates.sh` DEVEM exigir `SCAR_REQUIRE_PHYSICS_CORPUS=1` (setado por `Makefile.physics`) para falhar se os 16 arquivos SHA-256 locais estiverem ausentes, mantendo cobertura sintética (incluindo EDF+C 2-canais `EDF Annotations`) em clones limpos de CI/Colab sem os 26,23 MB gitignored.
3. **Compatibilidade Cross-OS `cuda_stub` & GCC `-Werror`:**
   - `.agents/skills/scar-native-engineering/resources/cuda_stub/cuda_runtime.h` envolve as sobrecargas `__device__` de `std::isfinite`/`std::isnan` em `#if !defined(__GLIBCXX__) && (__cplusplus < 202302L)` para não colidir com as declarações `constexpr` (`__host__ __device__`) da GNU `libstdc++` no Ubuntu `clang-18`.
   - Todos os testes C11 sob GCC `-O3 -Wall -Wextra -Werror` (`_FORTIFY_SOURCE`) DEVEM incluir `<sys/wait.h>` ao usar `WIFEXITED`/`WEXITSTATUS`, checar retornos de `fopen`/`fwrite` (`__wur`), e dimensionar buffers `snprintf` sem truncamento (`jbuf[2048]`).
4. **Higiene Colab GPU (`run_colab_cuda_job.py` & `Scar_Lean_Train_Colab_80GB.ipynb`):**
   - Abrir logs/JSON e todos os `subprocess` com `encoding="utf-8", errors="replace"`, falhar fechado em `grep rc != 1`, limpar `probe.best.sfield.scar` e `.uscar` antigo antes de novo treino, rodar as 4 suítes com `cwd = native/`, e passar dimensões tratáveis ao `scar_lean_cuda bench` (`--d-model 128 --batch 2 --seq-len 128 --steps 4`) para evitar travamento da referência CPU single-thread em VMs pagas.
