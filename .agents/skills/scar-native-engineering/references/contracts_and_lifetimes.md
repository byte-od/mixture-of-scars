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
| **`scar_run_atls_pass_internal`** | `[0..1]` (`{num, den}` de `gamma_scar`), `[4..5]` (`d_tau_gamma_new`), `[6..7]` (`d_tau_gamma_orig`) | `[6..7]` (junto com `d_codes_orig`, `d_a_orig`, `d_b_orig`) é fotografado **uma única vez antes de `p = 0`**; `d_vor` (`d_vor_recenter = nullptr` em `p < passes - 1` quando `flush_to_crystal_only != 0`) e `d_bp_f16` permanecem intactos até o último passe. |
| **`cuda_uvv_fold_fast_scar_into_vernier`** | `[2..3]` (`{mean_sq_all, act_frac}`), `[4]` (`alpha`) | Mede `rms_act = sqrt(mean_sq_all / act_frac)` apenas em blocos-8 não-vácuo (`blk8_sq > 1e-10`) sobre a casca canônica `Gosset E8` (`RMS == 1.000`) e aplica `alpha <= 1.0f` **somente** se `rms_act > 1.15` com `r_fast > 0`. |

### Regras Críticas de Transição Discreta e Promoção 7-Eixos
1. **Escape sem Armadilha de Vácuo (`0x00` / $D_8$):** `scar_uvv_commit_vernier_crystal_kernel` deve codificar `best_code` sobre `w_base_target = c_lut_e8[old_c] + (q_old + dq) * v_del` **sem clampar** `q_old + dq` antes de `scar_dev_encode_e8_lut_f64`; o clamp para `[q_lo, q_hi]` ocorre exclusivamente sobre o resíduo recentrado em `new_c`.
2. **Envelope Diádico Homotético `16:1` (`[-128, +112]`) e Downshift `UVV(8, r_fast) -> UVV(4, 0)` em 1 Passo:** Em `scar_uvv_commit_vernier_crystal_kernel` e `scar_atls_recenter_vernier_or_crystal_kernel`, `q_hi = 112` para `8-bit` (`[-128, +112] == 16 * [-8, +7] == [-0.5000, +0.4375]`) iguala exatamente o fecho convexo de `4-bit` (`0%` de corte assimétrico `[+0.4375, +0.4961]`), enquanto `scar_stage_op_gear` converte o momento (`mom_and_alloc_only = 1`, `d_flips_stage = nullptr`) e dobra `old_vor + bp@ap` diretamente em `4-bit` via `cuda_uvv_fold_fast_scar_into_vernier` (preservando `(d_ta_2bit, d_tb_2bit, gamma_scar)` bit-a-bit sem re-quantização ternária destrutiva, e sem `__restrict__` em `d_src_vor`/`d_dst_vor`).
3. **Ciclos Simpléticos Colineares (`scar_seed_collinear_cayley_flow_e8`, `m >= M0`):** Semeie sempre `codes_bot == codes_top`, **`tb_bot = -tb_top`** (antissimétrico `01 <-> 10`, mascarando `r_idx >= rs` com `00`) e **`gamma_scar = 0.0f`** no Dia 0 ($U \equiv V \implies R(\Delta t) = I$, `handoff_logit_cos == 1.0000000`, evitando cancelamento de $g_\gamma$ e de $b^T \text{res}$ sob gradiente skew $\nabla_V = -\nabla_U$).
4. **Consolidação Contínua `bp_f16` (`65%/step`, `fast_blend = 0.25f`), Dreno `ATLS` e Resfriamento em 3 Marchas (`Fase 2`):** `scar_uvv_commit_vernier_crystal_kernel` consolida `65%` de `d_bp_f16` por passo via `__shared__ float s_nbp[32]` (`bp_delta[rf] = __half2float(__float2half(0.35f * old_bp + proj)) - old_bp`, conservação algébrica `0-ULP`), `scar_run_atls_pass_internal` zera `d_bp_f16` ao final tanto em `do_heal_atls = 1` (`prefer_old = 0`) quanto em `flush_to_crystal_only = 1` (`prefer_old = 1`), `scar_l8_velocity_retract_kernel` preserva `was_subunit` (`w0_sq < 0.25`), e a Fase 2 de `scar_titan_cuda_auto_grow_train` resfria `UVV(8,16) -> [heal] -> UVV(4,0) -> [heal] -> L8(0,0)` (com aritmética `uint64_t` em `down4_idx`) para `export_logit_cos == 1.0000000`.
