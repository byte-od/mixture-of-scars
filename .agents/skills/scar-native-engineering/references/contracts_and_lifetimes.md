# Contratos Binários, Escalares e Vida Útil de Buffers em `native/`

## 1. Tabela Canônica de `SCAR_LID_HEAD_SCALARS` (`[16]` `float32`)

| Índice | Símbolo | Init $T=0$ | Clamp `[lo, hi]` | Papel no Forward | Kernel / Estágio do Adjunto Analítico |
| :-: | :--- | :-: | :-: | :--- | :--- |
| `0` | `mix_w0` | `0.22f` | `[0.05f, 2.50f]` | Peso da âncora de forma `cf` no readout | `scar_simplex_head_and_p1_bwd_kernel` (`uvv_titan_engine.cu`) / `scar_lean_cpu.c` |
| `1` | `mix_w1` | `0.22f` | `[0.05f, 2.50f]` | Peso da âncora de mundo `cw` no readout | `scar_simplex_head_and_p1_bwd_kernel` / `scar_lean_cpu.c` |
| `2` | `mix_w2` | `0.56f` | `[0.05f, 2.50f]` | Peso da âncora de bus `cb` no readout | `scar_simplex_head_and_p1_bwd_kernel` / `scar_lean_cpu.c` |
| `3` | `head_temp` | `10.0f` | `[0.50f, 16.0f]` | Temperatura base $T_0$ do readout `Tsallis-1.5` | `scar_simplex_head_and_p1_bwd_kernel` (`gl * inv_1pa * comb_v`) |
| `4` | `cap_gain` | `0.35f` | `[0.00f, 4.00f]` | Ganho epistêmico adaptativo $T_{\text{eff}} = T_0 / (1 + \frac{\text{cg}}{1 + 6 m_8})$ | `scar_simplex_head_and_p1_bwd_kernel` (`gl * d(T_eff)/d(cg) * comb_v`) |
| `5` | `reflex_temp` | `8.0f` | `[0.50f, 16.0f]` | Temperatura do sensor reflexo `Tsallis-1.5` | `scar_frontend_reflex_surprise_kernel` (`frontend_f2_scouts.cu`) / `scar_lean_cpu.c` |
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
- **Viva entre `scar_simplex_head_logits_fwd_kernel` e `scar_simplex_head_and_p1_bwd_kernel`:**
  `o_m8` (`[B * T]` floats guardando a margem top-8 $m_8$ de cada byte antes do escalonamento por $T_{\text{eff}}$).
- **Janela Bipartida Segura de `o_logits` (`[B * T, V]`):**
  1. No Estágio 1 (`cuda_frontend_f2_csr_fwd`), `o_logits` pode servir como workspace temporário `d_reflex_z_ws` quando `V > 2048` (antes do readout existir).
  2. No Estágio 4 (`scar_simplex_head_logits_fwd_kernel`), `o_logits` recebe os logits finais do head e permanece intacto até `scar_tsallis15_loss_bwd` concluir.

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
| **`cuda_uvv_step_local_tiled`** | `[0]` (`g_tau`), `[1]` (`g_gam`), `[8 .. 8 + ceil(tile_rows/32) - 1]` (`frob_sq_tile`) | Acumulados no passo tiled antes de `scar_uvv_update_tau_gamma_saddle_kernel`; se `do_heal_atls != 0`, `scar_run_atls_pass_internal` executa estritamente **após** o consumo de `[0..1]`. |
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
