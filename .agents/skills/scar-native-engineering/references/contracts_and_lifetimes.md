# Contratos do Motor `MoS` + `SCache`, Escalares, Lifetimes GPU & Treino (`native/`)

> **Escopo deste Manual:** Referência canônica do motor `MoS` + `SCache`, `HEAD_SCALARS`, lifetimes de arena GPU (`d_seq_ws`, `d_scalars`), containers do motor (`.sfield.scar v9`, `.uscar v2`, `.scarshard`, `.stel`, `ScarGhostArenaHeader`), `UVV`/`ATLS`, `Chunkwise WY`, `Dekker-WMMA`, avaliação canônica e exportação dual `best`+`final`.
> - Para containers científicos (`.scar v6` / `SC2DSCAR v1/v2/v3`, `SCARNDv1`, `SZR6 v1/v2`), Ruiz `FP64`, `elem_ref`, `0-ULP` lossless, `ScarPhysicalSCacheO1`, `Physics Lab`, `scar-cli`, build atômico Mach-O/POSIX e CI, consulte [scientific_codec_build_and_ci.md](./scientific_codec_build_and_ci.md).
> - Para execução remota em Google Colab GPU, throughput esperado e orçamento de VRAM, consulte [colab_cuda_80gb_runbook.md](./colab_cuda_80gb_runbook.md).

---

## 1. Tabela Canônica de `SCAR_LID_HEAD_SCALARS` (`[16]` `float32`)

| Índice | Símbolo | Init $T=0$ | Clamp `[lo, hi]` | Papel no Forward | Kernel / Estágio do Adjunto Analítico |
| :-: | :--- | :-: | :-: | :--- | :--- |
| `0` | `mix_w0` | `0.22f` | `[0.05f, 2.50f]` | Peso da âncora de forma `cf` no readout | `scar_simplex_head_grad_poles_gemm_bwd_kernel` (`uvv_titan_engine.cu`) / `scar_lean_cpu.c` |
| `1` | `mix_w1` | `0.22f` | `[0.05f, 2.50f]` | Peso da âncora de mundo `cw` no readout | `scar_simplex_head_grad_poles_gemm_bwd_kernel` / `scar_lean_cpu.c` |
| `2` | `mix_w2` | `0.56f` | `[0.05f, 2.50f]` | Peso da âncora de bus `cb` no readout | `scar_simplex_head_grad_poles_gemm_bwd_kernel` / `scar_lean_cpu.c` |
| `3` | `head_temp` | `10.0f` | `[0.25f, 12.0f]` (CUDA) / `[0.50f, 16.0f]` (C99) | Temperatura base $T_0$ do readout `Tsallis-1.5` | `scar_simplex_head_act_pullback_kernel` (`inv_1pa * S_comb`) |
| `4` | `cap_gain` | `0.35f` | `[0.00f, 4.00f]` | Ganho epistêmico adaptativo $T_{\text{eff}} = T_0 / (1 + \frac{\text{cg}}{1 + 6 m_8})$ | `scar_simplex_head_act_pullback_kernel` (`d(T_eff)/d(cg) * S_comb`) |
| `5` | `reflex_temp` | `8.0f` | `[0.25f, 12.0f]` (CUDA) / `[0.50f, 16.0f]` (C99) | Temperatura do sensor reflexo `Tsallis-1.5` | `scar_frontend_reflex_tsallis_and_dz_kernel` (`frontend_f2_scouts.cu`) / `scar_lean_cpu.c` |
| `6..12` | `ngram_w[0..6]` | `{0.40..0.04}` | `[0.01f, 2.00f]` | Pesos das 7 ondas esféricas causais `{0,1,2,3,5,8,13}` | `scar_f2_byte_to_poles_bwd_kernel` (`frontend_f2_scouts.cu`) / `scar_lean_cpu.c` |
| `13` | `tier_mix[0]` | `1.0f` / `0.50f` | `[0.05f, 1.50f]` (CUDA) / `[0.10f, 2.00f]` (C99) | Peso do ramo rápido `Chunkwise WY` no bus `SCache` | `scar_bus_fusion_bwd_kernel` (`scache_uscar_rrr.cu`) / `scar_lean_cpu.c` |
| `14` | `tier_mix[1]` | `0.0f` / `0.25f` | `[0.00f, 1.50f]` (CUDA; fixo `0.0f` em C99 Lean) | Peso do ramo `SlidingRing + USCARv2` (Titan) | `scar_bus_fusion_bwd_kernel` (`scache_uscar_rrr.cu`) |
| `15` | `tier_mix[2]` | `0.0f` / `0.25f` | `[0.00f, 1.50f]` (CUDA; fixo `0.0f` em C99 Lean) | Peso do ramo `Biorthogonal + Tri-Compass` (Titan) | `scar_bus_fusion_bwd_kernel` (`scache_uscar_rrr.cu`) |

---

## 2. Vida Útil das Fatias de `d_seq_ws` (`uvv_titan_engine.cu`) & `accum->d_scalars[0..63]` (`e8_substrate.cu`)

### 2.1 `d_seq_ws` (`0` `cudaMallocAsync` em regime permanente)
- **Vivas desde o Estágio 1 (Front-End) até o Estágio 5 (Pullback Front-End):**
  `o_b_ids`, `o_hf_raw`, `o_hw_raw`, `o_surp`, `o_p_off`, `o_b2p`, `o_p_st`, `o_p_len`, `o_p_surp`, `o_p_ctrl`.
- **Vivas desde o Estágio 2/3 (SCache & Macro-Ciclos) até o Estágio 4 (Reversão Simplética & WY Reverso):**
  `o_q_all`, `o_k_all`, `o_v_all`, `o_b_all`, `o_w_init`, `o_hf_p`, `o_hw_p`, `o_bus_p`, `o_idx_s12`, `o_idx_s2`, `o_t_cnts`.
- **Viva entre `scar_launch_simplex_head_logits_fwd` e `scar_launch_simplex_head_and_p1_bwd`:**
  `o_m8` (`[B * T]` floats guardando a margem top-8 $m_8$ antes de $T_{\text{eff}}$).
- **Slabs dedicados e reuso seguro em `d_seq_arena`:**
  - `o_ref_invn`: `[V]` `double` (`8B`-aligned via `SCAR_ALIGN64`), vivo apenas no Estágio 1 (`cuda_frontend_f2_csr_fwd`).
  - `o_mos_gq`: `[E * r_m, 3 * max_d + d_bus + 8]` `float`, vivo apenas dentro de `cuda_mos_grouped_2bit_bwd` (Estágio 5a).
  - `o_muon_wrk`: `[2 * max(V,E) * max(d_form,d_world,d_bus) + ...]` `float`; reutilizado no Estágio 1 como `d_reflex_gpoles_ws [V, d_form]` (morto antes do Estágio 6/7 de Muon).
  - `o_act_h` (`d_ghfb_ws`), `o_act_hy` (`d_ghw_ws`, dimensionado com **`max_d_hy = max(max(df, dw), db)`** para não invadir `o_act_hc` quando `db > max(df, dw)`), `o_act_bp` (`d_gbus_ws`): mortos após o Estágio 4/5b, reutilizados no Estágio 5c; `o_act_h` (`[max_P, max_d >= d_world]`) fica morto após o Estágio 7 e é reutilizado no Estágio 9 como `d_scratch_byte_gms` na redução `SMEM` bijetiva de `cuda_frontend_f2_csr_bwd` (`0` bytes extras de VRAM).
  - `o_uvv_ext`: slab disjunto para `uvv_tile_r = 1024` (`SCAR_UVV_EXT_TILE_ROWS_MAX`, `max_plastic_I <= 4096`) ou `512` (`> 4096`): `3 * uvv_tile_r * max_plastic_I + (uvv_tile_r >> 5) * 1024 + 2 * max_P * 32` floats, passado como `d_ext_work` (com `d_g_rot` como `d_ext_x_rot`) nas 7 chamadas `scar_step_e8_plastic`, preservando `ScarStreamingE8Accum::workspace_bytes < 4.5 MiB`.
- **Janela Tripartida de `o_logits` (`[B * T, V]`):**
  1. Estágio 1 (`cuda_frontend_f2_csr_fwd`): workspace `d_reflex_z_ws` (`2 <= V <= 65535`).
  2. Estágio 4 (`scar_launch_simplex_head_logits_fwd`): logits finais até `scar_tsallis15_loss_bwd` concluir.
  3. Estágio 5c (`scar_launch_simplex_head_and_p1_bwd`): primeiro `d_mteff_ws` e depois `d_cw_out` em `scar_simplex_head_p1_cw_gemm_kernel`.

### 2.2 Mapa de Slots de `ScarStreamingE8Accum::d_scalars` (`[64]` `float32`)

| Caminho / Função | Slots Usados em `accum->d_scalars` | Papel e Invariante de Disjunção |
| :--- | :--- | :--- |
| **`cuda_uvv_step_local_tiled`** | `[0]` (`g_tau`), `[1]` (`g_gam`), `[8 .. 8 + ceil(tile_rows/32) - 1]` (`frob_sq_tile`, até `56` slots -> `tile_rows <= 1024`, `n_ns_tiles <= 32`) | Consumidos por `scar_uvv_update_tau_gamma_saddle_kernel` **antes** de qualquer chamada `scar_run_atls_pass_internal`. |
| **`scar_run_atls_pass_internal`** | `[0..3]` (zerados antes de `gamma_scar` global; `[0..1]` `{num_gam, den_gam}`), `[4..5]` (`d_tau_gamma_new`), `[6..7]` (`d_tau_gamma_orig`) | `[6..7]` (com `d_codes_orig`, `d_a_orig`, `d_b_orig`) é fotografado **uma vez antes de `p = 0`**. Em cada passe `p`, `scar_atls_rank_quant_b_and_alpha_kernel` reduz $\alpha_r$ em SRAM (`sd_a[8], sd_b[8]`) para `d_alpha_r[0..eff_rs-1]`, e `[0..3]` é zerado antes de `scar_atls_accum_gamma_ls_kernel`. |
| **`cuda_uvv_fold_fast_scar_into_vernier`** | `[2..3]` (`{mean_sq_all, act_frac}`), `[4]` (`alpha`) | Mede `rms_act = sqrt(mean_sq_all / act_frac)` apenas em blocos-8 não-vácuo (`blk8_sq > 1e-10`) sobre a casca `Gosset E8` (`RMS == 1.000`) e aplica `alpha <= 1.0f` somente se `rms_act > 1.15` com `r_fast > 0`. |

---

## 3. Containers do Motor, `ScarBusArenaLayout` & `ScarGhostArenaHeader` (10 Spans)

1. **`.sfield.scar v9` (`SCARFDv9`) & Fonte Única `scar_operator_core.{h,c}`:**
   - `desc_offset >= 64` (`8B`-aligned), todo `byte_offset >= 64` (`64B`-aligned), `layer_id != 0` único e `scar_spans64_verify_disjoint` sobre `[0,64)`, tabela de descritores e todos os tensores em `scar_container.c`, `scar_engine_cpu.c`, `scar_metal_infer.mm`, `uvv_titan_engine.cu` e `scar_cli.c`.
   - `SCAR_LID_POINT3D_VEL_TA/TB` (`221/222`), `SCAR_LID_MIX_W_TA/TB(m)` (`+22/+23`) e `SCAR_LID_MIX_F_TA/TB(m)` (`+24/+25`) fixam `max_descs = 40 + 26 * M` (`SCAR_MAX_MACRO_CYCLES = 2038`, `max lid = 65509 <= 65535`, via `scar_sfield_v9_max_descriptors`).
   - **Validação Estrita `ADV-03` & `scar_sfield_v9_verify_layout_bytes_ex` (`0, -5..-9`):** rejeita `shdr.scar_rank == 0u` (`-8`), exige `rank >= 1` em todos os operadores `E8` primários identificados pelo predicado único `scar_sfield_v9_is_primary_e8_lid` (`scar_model_layout.h`: `BUS_QKV_E8`, `FLOW_F_E8(m)`, `FLOW_W_E8(m)`), e valida todos os descritores `SCAR_TKIND_TERN_PACKED` e `SCAR_TKIND_MOS_2BIT` via `scar_ternary_matrix_validate_2bit` (`-9`, rejeitando códigos `0b11` e bits de cauda não-nulos), espelhado em `scar_v9_tern_pair_ok`/`scar_sfield_v9_validate_mos_bank` (`scar_operator_core.c`) — mantendo operadores secundários legados (`TRI_COMPASS_E8`, `MIX_W/F_E8`, `POINT3D_VEL_E8`) retrocompatíveis com `rank == 0` (e `V3-10` em inferência/treino, nunca no Expander).
   - Exigir `expected_kind` exato nas 5 classes (`E8_CODES`, `TERN_PACKED`, `POLE_F32`, `BUF_F32`, `MOS_2BIT`); rejeitar descritores opcionais corrompidos mesmo em `lean_mode == 1` e `MIX_W/F` órfãos sob `SCAR_SFIELD_FLAG_LEAN_CORE`; no loader CUDA (`uvv_titan_engine.cu`), validar `req_aux`/`TRI_COMPASS` contra `!hdr_lean` antes de aplicar `cfg_override->lean_mode == 1` (proibindo `lean_mode == 0` sobre header Lean) e desabilitar uniformemente `VALUE_POLE` (inclusive em `Ghost-Jump` CPU), `BEHRENS_SCHARF`, `TRI_COMPASS` e `MIX_W/F` sem double-free.
   - **Operadores Ativos & Dimensionamento Único:** `scar_core_op_is_active` / `msl_op_is_active` sanitizam `tau_base` e `gamma_scar` (`NaN -> 0`) mantendo ativos operadores puros de cicatriz (`tau_base == 0.0f && rank > 0u && gamma_scar != 0.0f`). Usar sempre `scar_op_xa_scratch_per_row_floats(r_tot)` (`max(4u, r_tot + 2u)` por causa de `d_row_exp`/`d_row_flags + d_any_ext` nos 2 últimos slots, inclusive em `d_flow3d_ws`) e `scar_op_uvv_{vor,mom}_bytes` (`d_mom_q` ocupa `rows * cols` `int8` tanto em `vernier_bits == 8` quanto em `0` `L8`, e `rows * (cols >> 1)` `int4` apenas em `vernier_bits == 4`).

2. **`.uscar v2` (`USCARv2\0`), `.scarshard` (`SCSHARD1`) & `.stel` (`SCARTEL1`):**
   - **`.uscar v2`:** intra-bucket `poles_block_off + poles_len <= dual_poles_off`, `dual_poles_off + poles_len <= cholesky_l_off`, `cholesky_l_off + chol_len <= self_gain_off`; bijeção ativa `1 <= r_eff <= max_rank`, `bucket_id < num_buckets`, `local_slot < dir[bucket_id].leaf_count`, `slot_meta_ids[local_slot] == cid` e par `(bucket_id, local_slot)` único; `scar_spans64_verify_disjoint` global antes de `slot_crc32` ou `CRC32` incremental $\text{GF}(2)$.
   - `uscar_v2_refresh_bucket_duals` exige `dw > 0 && 1 <= cap <= 64` e `biorth_lambda` finito; em `scache_uscar_rrr.cu` (`sync_to_mmap`), atualizar `hdr.num_cartridges = meta_cursor` **antes** de chamá-la. `uscar_v2_build_bucket_centroids_e8` impõe `1 <= num_buckets <= 16777216`, `8 <= d_world <= 65535` (`& 7 == 0`) e guarda overflow. Solver biortogonal equilibrado $2^E$ único: `scar_biorth_refresh_duals_2e_f32` (`e_norm = 0` para `||P_i||_2 ∈ [0.25, 8.0)`, `L_P = D L_Q`, `P_tilde = D^{-1} Y`, `self_gains` em `FP64`, compartilhado por `scar_uscar_v2.c` e `scar_engine_cpu.c`) e `msl_biorth_chol_trsm_generic` no Metal.
   - **`.scarshard`:** `64 <= offsets_off`, `offsets_off + (num_sequences + 1) * 8 <= bytes_off`, offsets monotônicos `[0 .. total_bytes]`. `scar_shard_sample_frontier_batch` (`--frontier-scouts <1..16>`) grava `B` floats em `out_salience_opt[0..B-1]` (jamais um único `&float`).
   - **`.stel`:** `ring_capacity > 0`, `write_head < ring_capacity`, `(total_steps_logged == 0) => (write_head == 0)` e `frame_stride_bytes >= sizeof(uint64_t) + (16 + num_layers + num_mos_experts) * sizeof(float)`.

3. **Layout Único `SCache` (`ScarBusArenaLayout`) & Verificador Único 10-Spans `ScarGhostArenaHeader`:**
   - `scar_bus_state_compute_layout` e `scar_bus_state_bind_arena` (`scar_operator_core.{h,c}`) unificam CPU (`prefix_bytes = 0, on_device = 0`), Metal (`prefix_bytes = 64, on_device = 1`) e CUDA (`prefix_bytes = 0, on_device = 2`) com guardas de wrap 32/64-bit e `biorth_buckets` canonizado como `(raw_bbk > 0 && bs >= raw_bbk) ? raw_bbk : 1u` (inclusive em `cuda_scache_bus_workspace_floats` para fatiar `tmp_bio_chol` na arena com `0` `cudaMallocAsync`).
   - **`ScarGhostArenaHeader` & `scar_ghost_arena_verify_header` (`10` Spans Unificados — `ADV-04`, `V701-PAIR-01`, `V701-AUD-RES-01`):** centralizam a validação Law-1 dos `10` intervalos (cabeçalho + 9 slabs, incluindo `off_work_f32` `72*d_cap + 16384` floats, `max_branches in [1,64]`, `horizon_steps in [1,32]`, `d_cap >= max(df,dw,db,dk,G)`, `4B`-aligned, disjunção global via `scar_spans64_verify_disjoint`) em `scar_engine_cpu.c`, `scar_metal_infer.mm`, `uvv_titan_engine.cu` e nas 3 suítes de teste. **Regra estrita:** testes DEVEM instanciar `ScarGhostArenaHeader` diretamente de `scar_operator_core.h` — **zero** structs mirror locais (`*Mirror`, `LocalGjHdr`, `TestGhostArenaHdr`, `ScarGhostArenaHeader2`) em `tests/`.

---

## 4. Plasticidade `UVV(8,16)` (`0.0-ULP`), `ATLS` Deflacionado, `O(1)` em `M` & Resfriamento `QMC`

1. **Cristal Aninhado (`0.0-ULP`, `logit_cos == 1.0000000`) & Escape sem Armadilha `0x00`:**
   - Em `ScarTitanCudaEngine`, `forward` e `bwd_x` avaliam estritamente o cristal alvo `(d_codes_u8, nullptr, 0u, d_ta_2bit, d_tb_2bit, nullptr, nullptr, ..., r_fast = 0)`, enquanto `scar_step_e8_plastic` evolui o estado composto `(d_codes_u8, d_vor, bp_f16 @ ap_f16, d_mom_q, d_ta_2bit, d_tb_2bit, d_tau_gamma)` com atualização ternária `2-bit` em todas as marchas `{0, 4, 8}`.
   - `scar_uvv_commit_vernier_crystal_kernel` codifica `best_code` sobre `w_base_target = c_lut_e8[old_c] + (q_old + dq) * v_del` **sem clampar** `q_old + dq` antes de `scar_dev_encode_e8_smem_octad` (`scar_core_conway_sloane_encode_vec8`); o clamp para `[q_lo, q_hi]` ocorre apenas sobre o resíduo recentrado em `new_c`.
   - `scar_stage_op_gear` chama `cuda_uvv_switch_gear_buffers` em modo **pura-fase (`d_codes_u8 = nullptr`)** (envelope homotético `16:1` `[-128, +112]` em `8-bit` vs `[-8, +7]` em `4-bit`, ou *carry* para `d_new_mom_q` em `0-bit`), preservando `(d_codes_u8, d_ta_2bit, d_tb_2bit, d_tau_gamma)` bit-a-bit (`max_abs_diff == 0.0f` em `8 <-> 4 <-> 0` e em `anneal_and_export_v9`). `scar_flush_op_crystal` é não-destrutivo e `scar_titan_cuda_set_plasticity_gear` aloca `d_atls_ws` na Fase 1 antes de mutar `eng->cfg`.

2. **Deflação `ATLS` Posto-a-Posto, `ap_f16` Vivo (`r_s == 0`) & Calibração Zero-Sync (`V1`/`GoldenSlice`/`Behrens–Scharf`):**
   - `scar_run_atls_pass_internal` fatora sequencialmente `r = 0 .. eff_rs - 1` (`d_alpha_r`, `0` matrizes `[O, I]`), mascara sempre bits superiores quando `(r_s & 3) != 0` (assim como `scar_expand_e8_ternary_segmented`), zera `d_bp_f16` ao final e roda também com `vernier_bits != 0 && r_s == 0` para alinhar/ortogonalizar `d_ap_f16` via `MGS2`.
   - `d_cum_cov_blocks` + `has_v1_cov` consolidam `V1`, `GoldenSlice` e `Behrens–Scharf` em `do_heal_atls != 0` 100% Zero-Sync. `Behrens–Scharf [16, dk]` DEVE calibrar sobre covariância de chaves em `d_key` (jamais `bus_qkv.d_cov_blocks` de entrada `[df+dw]`), e ambos `GoldenSlice` e `Behrens–Scharf` recebem adjuntos analíticos por passo.
   - `scar_dev_coop128_mgs2_row_orthonormalize_f32` pré-equilibra em `2^E` para `[-2,+2]`, usa `tot <= max(1e-12, 1e-12 * init_n2)` (imune a fantasmas `float32` até `D = 65472`, `±FLT_MAX` e `1e-42f`); `scar_lean_cpu.c` Stage 8d projeta todas as 8 linhas tangentes contra `u_gs` pré-passo imutável em 2 passos (zero aliasing). **Regra `sm_120`:** todo laço externo com `__syncthreads()` em `GoldenSlice`, `Behrens–Scharf` e `ATLS ap_f16` DEVE carregar `#pragma unroll 1`.
   - **Invariância de `POINT3D_POLES::dirs3 [16, 3]` + `V1`:** os 48 floats `dirs3` são o reticulado-alvo fixo em $S^2$ da distância Chamfer-OT — **jamais** aplicar descida de gradiente em `dirs3`; apenas os polos semânticos `[16, dw]` treinam, protegidos por `V1`.

3. **Zero Fita $\mathcal{O}(M \cdot B \cdot T)$, Ciclos Colineares & Resfriamento `Cosine lr + Noble-8 QMC`:**
   - `scar_titan_cuda_train_step_no_grad` e `scar_lean_cpu_train_step_no_grad` operam em memória $\mathcal{O}(1)$ em relação a `num_cycles` (`M`), invertendo estados `(phf, phw)` por `-dt` em ordem estritamente reversa nos tiles Strang e atualizando cada ciclo `m` logo após seu próprio pullback de entrada.
   - `scar_seed_collinear_cayley_flow_e8` (`m >= M0`) semeia `codes_bot == codes_top`, `tb_bot = -tb_top` (mascarando `r_idx >= rs` com `00`) e `gamma_scar = 0.0f` ($U \equiv V \implies R(\Delta t) = I$, `handoff_logit_cos == 1.0000000`).
   - `--cosine-lr` e `--lr-min-scale <float>` (`[0.0, 1.0]`, aceitando subnormais `1e-42`, default `0.10`, fail-closed fora do intervalo) acoplam a amplitude `Noble-8 QMC` em `(-0.5, +0.5)`: `min(0.25f, 8.0f * lr)` em CUDA e `min(0.35f, 10.0f * lr_e8_c)` em C99.

---

## 5. `Chunkwise WY` em SRAM $\mathcal{O}(1)$, Gating Zero-Sync `RRR` & `Ghost-Jump` `d_key`

1. **`Chunkwise WY` Cooperativo (`scache_uscar_rrr.cu`):**
   - `scar_dev_wy_invert_unit_lower64_inplace` inverte a metade inferior de `s_Lkq[64][66]` *in-place* (`diag == 1.0f`, `#pragma unroll 1`, barreiras uniformes; metade superior `col = c + 1` empacota `M = kq`), mantendo `beta[c]` fora de `N` para preservar a faixa `FP64` de `(double)s_bet[c] * (vc_s - g_inc * w0_k_d)`.
   - Orçamentos estritos de `__shared__` (`<= 48 KiB`, `0` `.local`): `scar_wy_fwd_scan_kernel` = **`27.13 KiB`** (`27,784 B`, paralelizado em `gridDim.z = ceil(d_sub / 16)` quando `d_key > 64`), `scar_wy_bwd_scan_kernel` = **`44.64 KiB`** (`45,712 B`, `<= 44.77 KiB` incl. `coop128`), solver biortogonal `2^E` (`scar_bus_ring_biorth_{fuse,bwd}_kernel`) com `__shared__ double s_bio_y[64 * 16]` (sem `__restrict__` para chamadas in-place `(gb_duals, gb_duals)` e `uint64_t num_pairs`) = **`40.30 KiB`**.
   - **Cache $\mathcal{O}(1)$ `g_u_ext` & Adjunto Reverso 2-Passos (`use_chunk_bwd`):** jamais aloque fitas `[max_chunks * G, dk, dk]`. Para `(d_sub > 64 || d_key > 64) && d_key >= C_max && slots_per_bg >= 8`, `scar_wy_bwd_scan_kernel` armazena `U` em `g_u_ext` (`bg_base + 3 * mat_sz`) e `A -> dA` in-place no slot morto `g_w_cur` (`bg_base + mat_sz`) com `0` slots extras em `d_wy_ckpt` (`slots_per_bg == 12`, `SCache_dB == 0`).
   - **Gating Zero-Sync `.uscar v2`/`RRR`:** `cuda_uscar_route_e8_top_buckets` e `scar_uscar_eval_top_buckets_kernel` curto-circuitam na GPU via `d_total_minted` e `d_gate_nonzero` (`d_any_tr`) sem `cudaMemcpy` D2H.

2. **`Ghost-Jump` em `d_key`, Livre de WAR-Race & Cossenos Subnormais:**
   - Metal (`scar_metal_speculative_ghost_jump`) e CUDA (`scar_titan_cuda_speculative_ghost_jump`) projetam `[h_form | h_world]` via `BUS_QKV_E8 + 2-bit` (+ `Behrens–Scharf` em Titan) para `d_key` real em 1 único command buffer/stream (Zero-Sync), preenchendo `VirtualGhostJumpDelta` quando `gj->delta_arena != NULL`.
   - Em CUDA `Ghost-Jump`, indexar linhas de `d_cond` pelo stride exato do fluxo (`in_ff_padded` / `in_padded`, nunca `max_in_flow` quando `df != dw`).
   - Em Metal (`k_gj_scache_ro_dkey`) e CUDA (`scar_gj_scache_ro_dkey_kernel`), ler `const uint has_kp = d_virt_has_kp[row];` **antes** do ramo `if (has_kp != 0u)` e escrever `if (tid == 0 && has_kp == 0u) d_virt_has_kp[row] = 1u;` **somente após** a convergência da barreira (`threadgroup_barrier` / `__syncthreads()`).
   - Normalização de cossenos sub-unit (`1e-5f`) e subnormais (`1e-42f`): `scar_safe_state_cos_f32` (CPU `FP64`), `msl_safe_state_cos_{serial,dev}` + `hp_amax > 0.0f` (Metal `2^E`) e CUDA `> 1e-300` sem atalho `kn2 <= 4.0`.

---

## 6. Aceleração `M5.2`–`M5.12` (`Dekker-WMMA` Ancorado, Zero-Atomic, Zero-Spill, Pré-Empacotamento `1×`, `E8` Conway–Sloane & `F2` SMEM)

1. **`2-Slice FP16 Dekker-WMMA` (`m16n16k16` `FP16 -> FP32`):**
   - `Gosset E8` + `Vernier` têm `<= 9` bits de mantissa -> `1` fatia `__half` com `0.0-ULP`. Ativações/gradientes `float32` equilibrados por linha/tile em `[-2, +2]` via `scar_pow2_scales_from_amax_2e` dividem-se em `h_hi` + `h_lo * 2048`, reconstruindo `22+` bits `FP32`.
   - Proteger com `#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)` (fallback `FP32` SMEM para `sm < 70`), strides múltiplos de `8` `__half` (`16B`) e `4` `float` (`16B`), operações `wmma` 100% warp-uniformes e `<= 48 KiB` `__shared__`/CTA.
2. **GEMMs Zero-Atomic (`Reflex`, `SimplexHead`, `MoS` Multi-CTA, Pullback Ternário Fatorado):**
   - **`Reflex` (`frontend_f2_scouts.cu`):** `0` `atomicAdd` em `REFLEX_POLES`; normalizar polos uma vez, avaliar `d_reflex_z_ws` (`o_logits`), acumular `dz^T @ hf_prev` em `d_reflex_gpoles_ws` (`o_muon_wrk`) e projetar em $P_{u_v^\perp}$ com escala uniforme `inv_pn` antes do clamp `float32`.
   - **`SphericalCapSimplexHead` (`uvv_titan_engine.cu`):** gather `d_byte_to_pulse[bt]` no loader de tile (`0` buffers extras `[B*T, D]`) e `0` `atomicAdd` em `d_grad_out_{form,world,bus}`.
   - **`Grouped 2-Bit MoS` Multi-CTA & `Cayley` (`cayley_mos_grouped.cu`):** grid `dim3(E, grid_chunks)` com redução local SMEM + clamp `[-atomic_cap_cta, +atomic_cap_cta]`, atualização $C^1$ passando **`expert_id` explícito** (nunca `blockIdx.x` bruto) em `Noble-8 QMC`, e Gram `s_vtu/s_vtv/s_utu` cooperativo entre 4 warps.
   - **Pullback Ternário Fatorado (`e8_substrate.cu`):** `FWHT-64` única (`d_ext_x_rot = d_g_rot`), `XA = X_rot @ A_pre^T` e `DYB = clamp(dY) @ B_pre` via `Dekker-WMMA`, `g_gamma` em `FP64`, `ga`/`gb` com `0` `atomicAdd` (suportando `r_s > min(32, tile_rows)` via `d_a_snap`, `O` arbitrário e `n_act == 0`).
3. **Tiles Largos `UVV`, `Newton–Schulz` SMEM, `E8` Conway–Sloane & `F2` SMEM Bijetivo:**
   - `ScarStreamingE8Accum < 4.5 MiB` (`Gate 10.1a`); tiles `256..1024` linhas (`SCAR_UVV_EXT_TILE_ROWS_MAX`, `<= 32` NS tiles `<= 56` slots `d_scalars[8..63]`) vêm exclusivamente de `o_uvv_ext`. `scar_ns_tile32_gram_bmat_kernel` usa `scar_dev_dekker_wmma_step_32x32_k64_persist_reg` direto em registradores e é compartilhado entre `UVV` e `Muon`.
   - `scar_dev_encode_e8_smem_octad` (`tid < 8`, 1 thread/octade em `.shared` puro delegando a `scar_core_conway_sloane_encode_vec8`, ordem estrita Voronoi `D8`/`Spinor`/`H_8`) reduz `row_flips` estritamente em warp 0 via `scar_dev_warp0_accum_flips`.
   - `scar_f2_poles_smem_reduce_bwd_kernel` (`64` threads, `33.0 KiB < 48 KiB`, índice bijetivo `(tid + (sh & 63)) & 63`, skip CTA-uniforme `any_hit`) reutiliza `d_act_h` (`d_scratch_byte_gms`) para qualquer `V >= 2`.
   - `SCAR_CUDA_PROFILE_STAGES=1` só cria/registra `cudaEvent_t` quando `sync_metrics_to_host != 0` (`0` sincronismos extras).
4. **Disciplina `M5.8–M5.13+` (`2 CTAs/SM`, Zero-Spill WMMA, `Chunkwise WY 16×64×16`, Pré-Empacotamento `1×`, ITS Convergente, Stub Clang & `racecheck`):**
   - **Zero `#pragma unroll 1` em arrays de fragmentos WMMA:** jamais anote `#pragma unroll 1` em laços que indexem `nvcuda::wmma::fragment` (`c_hh[ni]`/`c_lh[ni]`), pois força `nvcc` a alocar `264 B+` na pilha `.local` (`+0.75 s/step`); use `#pragma unroll` com `__syncthreads()` fora do laço (apenas `__syncwarp()` dentro).
   - **Separação `fast/prepack` vs `ext` & `ptxas -v` obrigatório (`M5.11b/M5.12`):** nunca mescle caminho rápido `2 CTAs/SM` (`<= 116 regs`) e fallback `ext` (`~190 regs`, `1 CTA/SM`) no mesmo `__global__`; separe em dois kernels complementares com curto-circuito Zero-Sync em GPU (`d_any_ext` / `d_dy_tile_ext | d_x_tile_ext`). Sob `__launch_bounds__(256, 2)` (`128 regs/thread` em `sm_80`), valide sempre **`ptxas -v` para `sm_80`** (`0 B stack / 0 B spill`, `smem <= 48 KiB` via `union` `st[2]`/`t_tmp`/`c_acc`, swizzle 64-bit L2, 2-stage 1-barreira e `s_e8_h16` com `4× HFMA2`) junto de `compute-sanitizer memcheck + racecheck` (`0` erros, `0` hazards).
   - **Pré-empacotamento `1×` no produtor & verificação pós-transformada (`M5.11–M5.12`):** pré-empacote 1× buffers relidos dezenas de vezes (`x_rot_buf` em octades `(hi8, lo8)` com `0 B` extra de VRAM; `d_x^T`/`d_dy^T` em `ScarUvvPrepackLayout` 64B-alinhado com fatoração `2^(ea[r]+eb[c])` no epílogo e limite de contraste `<= 2^18` por fatia `K=32`). Em `FWHT-64`, **nunca confie em guarda pré-transformada (Parseval)**: valide o contraste **pós-`FWHT-64` por fatia de 32 elementos** (`1 warp == 1 fatia`, `s_downgrade_w[8]`) com downgrade automático para `float32` bruto (`Gate 11.9 Pass 4`, cancelamento `2^-37` + vácuo `0x00`).
   - **Seleção não-gulosa de `tile_rows`, convergência ITS & `uint64_t` anti-overflow (`M5.12`):** ao particionar `d_ext_work` entre buffers de tile e cauda `prepack`, execute Pass A (maior `cand` que preserva ambos) antes do Pass B legado para evitar roubo da cauda `prepack` em `max_plastic_I > 6144` ou `O > tr_ext`. Nunca coloque `__shfl_sync(SCAR_FULL_WARP_MASK, ...)` dentro de ramos divergentes (`sm_70+` ITS UB); execute todos os shuffles convergentemente e selecione em registradores. Em launchers/kernels de tiles (`NS`/`UVV`/`WY`), use `uint64_t r0_u64 = (uint64_t)blockIdx.x * 32ULL` e `R - r0 >= 32` (zero overflow `int32` em `INT_MAX`).
   - **Stub Clang CUDA (Gate 2), `NaN`-Poisoning Real & Testes Não-Vacuosos (`Gates 11.9–11.10`):** use tipos padrão (`uint64_t`, `{0.0f, ...}` em vez de `uint2`/`make_float4`) para preservar o verificador LLVM IR Lei 6; envenene com `NaN` todos os outputs e scratches (`d_y_out`, `d_dx_rot_scratch`, `d_xa_scratch`, `d_ext_work`), dimensione `d_mom_sc_f16` sempre como `O * (I >> 6) * sizeof(__half)` usando `scar_op_uvv_{vor,mom}_bytes`, e exercite Split-K no caminho `prepack` com entradas normais (não só extremos `1e20` que desviam para `ext`).
   - **Aceleração `SCache` + `Chunkwise WY 16×64×16 Dekker-WMMA` (`M5.13` / `P2`) & `racecheck` Obrigatório:** em kernels `SCache Prep` paralelo, `Ring/Biorth 256T` e `Chunkwise WY 16×64×16 Dekker-WMMA` (bem como em todos os novos kernels CUDA científicos `P4`), exigir na validação em GPU real **`nvcc -Xptxas -v sm_80` com `0 B stack / 0 B spill`**, **`compute-sanitizer --tool memcheck` (`0` erros)** **e** **`compute-sanitizer --tool racecheck` (`0` hazards / `0` warnings)**.

---

## 7. Avaliação Canônica `L_FY`, Exportação Dual `best`+`final` & Governança CLI (`AGENTS.md §4.3`)

1. **Perda Exata Fenchel–Young `Tsallis-1.5` & Alinhamento Multi-Janela (`scar_math_2e.h`, `scar_engine_cpu.c`):**
   - `scar_tsallis15_fenchel_young_loss_f64`: bissecção de 52 iterações em `FP64` invariante a translação (`z_i - z_max`), zerando `out_probs_opt` e `*out_support_cnt_opt` em entradas inválidas, e separando `raw_tie` de `eff_tie` no fallback `sum_p <= 1e-18`.
   - `scar_canonical_eval_run_backend`: cada janela `w ∈ [0..W-1]` avalia `t_lim = (w + 1u < W) ? T : (T - 1u)` (`B * (W * T - 1)` alvos exatos); para `V < 256`, proteger `false_vac_hits` com `if (tgt != 0u && actions[idx] == 0u)`.
   - `ScarCanonicalEvalReport` reporta `G0/S1/S2`, `ooc_mask` `0x00`, `Suffix Automaton LCS` $\mathcal{O}(N)$ e hits dinâmicos `.uscar v2`; `scar_canonical_count_uscar_active` valida `uscar_v2_verify_full_bytes`, `d_world`/`d_bus`, itera `0 .. num_cartridges - 1` e cruza com `sum(bkt.active_count)`.

2. **ARC Metal, `Ghost-Jump` GPU & Ciclo de Vida de VRAM em `scar_train_main.cu`:**
   - Em `scar_metal_infer.mm`, usar sempre `__strong id<MTLBuffer>*` (jamais `__autoreleasing*` em helpers chamados de C) e envolver `[st_buf contents]` (`NS_RETURNS_INNER_POINTER`) num `@autoreleasepool` local.
   - Em avaliação GPU (`CUDA`/`Metal`), inicializar `VirtualGhostJumpDelta` leve (`delta_arena = NULL, byte_footprint = 0u`) sem teto host de `8 MiB`, e em rollouts iterativos sobre `st_stream` já populado passar apenas os bytes recém-gerados `(ghost_sample_utf8, gen_len)`.
   - Em `scar_train_main.cu` (`--val-shard`), verificar `scar_shard_verify_mmap` antes do treino e liberar `h_batch`, `h_ooc`, `bus_state` e `eng` de treino **antes** de chamar `scar_titan_cuda_evaluate_canonical` (evita pico duplo de VRAM e conflito de `mmap` gravável em `.uscar v2`). Inicializar todo `ScarMmapView` com `.fd = -1`.

3. **Zero-Sync em Runs Curtos, Exportação Dual Atômica & Anti-Aliasing POSIX (`SOV-01`, `V701-SOV-01`, `R2-SOV-01/02`, `R2-SYS-01..03`):**
   - **Fonte Única DRY & I/O Não-Bloqueante (`R3-SYS-IO-01`):** `scar_cli_derive_best_sfield_path` e `scar_cli_derive_best_uscar_path` (`scar_cli_args.h`) + `scar_open_regular_fd` (`O_NONBLOCK` + `fstat` `S_ISREG` + clear `O_NONBLOCK`), `scar_fopen_regular_ro`, `scar_paths_may_alias`, `scar_open_unique_tmp_fd` (32 tentativas `splitmix64` + `O_CREAT|O_EXCL|O_WRONLY|O_NOFOLLOW`), `scar_write_buffer_atomic` (`fsync` + `rename`) e `scar_copy_file_atomic` são fonte única em todos os leitores/escritores C99/Metal/Physics (`scar_mmap_open`, `scar_metal_infer.mm`, `scar_deflate_sha256.c`, `scar_physics_io.c`; zero deadlock em POSIX FIFOs/dispositivos).
   - **Anti-Aliasing POSIX Fail-Closed (`R2-SYS-02`, `R3-SYS-IO-01`):** `scar_paths_may_alias` checa `(st_dev, st_ino)` via `stat`/`lstat` e executa `scar_canonicalize_path_ex` como *walker* esquerda-para-direita (`128` dereferências, `readlink` sobre `PATH_MAX + 1` rejeitando `rl >= PATH_MAX`), falhando fechado se `stat` do ancestral falhar e registrando o ancestral existente mais profundo `(ancestor_dev, ancestor_ino)`, `missing_depth`, `suffix_off` e sensibilidade a caixa (`#ifdef _PC_CASE_SENSITIVE`, fallback fail-closed no Darwin, comparação ASCII sem locale). Assim captura APFS Firmlinks (`/tmp` vs `/System/Volumes/Data/private/tmp`), bind mounts Linux e arquivos `ENOENT` case-insensitive mantendo nomes distintos (`model` vs `model.best`) livres de falsos positivos.
   - **Zero-Sync em Runs Curtos, `--auto-grow` & Paridade Dimensional/Temporal `best`/`final`/`.uscar` (`R2-SOV-01/02`, `R3-SOV-SYNC-01`):**
     - `scar_auto_grow_default_config` aceita `total_steps >= 2u` (CLIs rejeitam `--auto-grow --steps 1` fail-closed), calcula `min_lean_steps`/`max_lean_steps < steps` e fixa **`check_every = (steps >= 100u) ? (steps / 10u) : 10u`** (Zero-Sync preservado).
     - Em `scar_titan_cuda_auto_grow_train`, validar **4 cross-alias checks** entre `{out_sfield_path, best_sfield_path}` e `{uscar_path, best_uscar_path}` e abrir `--uscar` pré-existente com `writable = 1` upfront (rejeitando `0444` antes da Fase 1); quando `p1_uscar == NULL` (`d0 != d1` ou sem `--uscar`), fixar `cfg1.rrr_rho_thresh = 0.0f` na Fase 1 (cristal puro sem dreno RRR descartado em VRAM); quando `p1_uscar != NULL` (`d0 == d1`), estagiar o snapshot `.uscar` da Fase 1 em `p1_best_uscar_tmp` junto de `p1_best_tmp` (nunca sobrescrevendo `best_uscar_path` durante a Fase 1; espelhado em `scar_lean_main.c`) e publicar `best_uscar_path` atomicamente somente **após** a promoção de `best.sfield.scar` ter sucesso.
     - **Armadilha Fail-Open do `rename()` Atômico em Auto-Criação (`R3-SOV-01`):** Jamais chame `uscar_v2_create_file` apenas porque `scar_mmap_open` falhou (`rename()` sobrescreveria corrompidos/`0444`). Tanto CUDA (`scar_titan_cuda_load_internal`) quanto CPU/Metal (`scar_lean_ensure_uscar_dim`) DEVEM testar `lstat(uscar_path, &st) != 0 && errno == ENOENT` antes de auto-criar, e validar CRC + `(d_world == d1 && d_bus == d1)` de qualquer `--uscar` pré-existente antes da Fase 1.
     - No `scar_lean train` C99/Metal (`scar_lean_main.c`), aplica-se o mesmo piso `ckpt_every >= 10`, alinha-se `--uscar` com CUDA (`scar_lean_ensure_uscar_dim`), e promove-se `final` e `best` da Fase 1 para `(td, tdk, tm, te, tk, e3d_ovr)`.
   - Em `scar_train_main.cu --resume`, validar `scar_sfield_v9_verify_layout_bytes_ex` + `rh.desc_offset >= 64 && (rh.desc_offset & 7) == 0` + `rh.num_cycles in [1, SCAR_MAX_MACRO_CYCLES]` antes de `.stel` e rejeitar flags arquiteturais/auto-grow conflitantes (incluindo `--base-rank`/`--mos-rank`/`--mos-topk`).

---

## 8. Contratos DRY-First, Polaridade de Helpers, Dispatch Estático SMEM & Verificador LLVM IR Lei 6

1. **Polaridade de `scar_checked_mul_sz` (Armadilha P0):**
   - `scar_checked_mul_sz(a, b, &out)` (`scar_codec_internal.h`) segue convenção POSIX: retorna **`0` em sucesso** e **`-1` em overflow**.
   - **Jamais** escreva `if (!scar_checked_mul_sz(...))` (inverte a guarda); use sempre **`if (scar_checked_mul_sz(a, b, &out) != 0)`**, pareado com `a > SIZE_MAX - b` e guardas simétricas `INT32_MAX - headroom` tanto no `forward` quanto no `backward`/`adjoint` (ex.: `cayley_mos_grouped.cu`).

2. **Dispatch Estático `CUDA` Lei 6 (`template <bool UseSmem>` / `<bool WriteOut>`):**
   - **Zero decay runtime `.shared` $\leftrightarrow$ `.global`:** jamais passe ponteiro `__shared__` em ternário runtime, `if/else`, struct/agregado ou chamada device não-inlined que possa receber ponteiro não-`.shared`.
   - Especialize caminhos SMEM/global em tempo de compilação com **`template <bool UseSmem>`**: `scar_mos_grouped_2bit_accum_bwd_parallel_kernel` (SMEM dinâmica vs `d_gq_buf` global) e `scar_dev_biorth_solve_2e_block256` + seus chamadores `scar_biorth_refresh_duals_2e_block256` / `scar_dev_biorth_bwd_bucket_step256` com guarda explícita `(!UseSmem || m_bkt <= 64u)`; quando o helper for `__forceinline__` (`SCAR_DEV`, ex.: `scar_dev_rrr_qr_deflate_work128`), invoque-o a partir de ramos `if/else` disjuntos sem mesclar ponteiros. Nos helpers de pesos (`scar_dev_scache_ring_weights_warp_f32<Threads, WriteOut>` e `scar_dev_scache_biorth_weights_warp_f32<Threads, WriteOut, ApplyHgateToOut>`), proteja a escrita com `if constexpr (WriteOut)` + guarda de ponteiro nulo (`out_rw != nullptr` / `out_bw != nullptr`).

3. **Blindagem `FP64` & Anti-Aliasing nos Operadores Unificados:**
   - `scar_dev_atomic_grad_cap_f64(denom, frac)`: clampa `frac` em `(0, 0.5]`, retorna `0.0` quando `denom == +Inf` (evita `+Inf -> +Inf`) e retorna `base_cap = safe_frac * FLT_MAX` quando `denom` é `-Inf`, `NaN` ou `<= 1.0`.
   - `scar_dev_goldenslice_project128_f32<NormalizeUnit>`: normalizar em 2 passos `FP64` escalados por `amax_tot` (ortogonalidade exata em `±FLT_MAX` e `FLT_TRUE_MIN`).
   - `scar_dev_cholesky_qr2_tall`: pré-equilíbrio `2^E` por coluna + piso relativo `dmax` + `#pragma unroll 1` no laço `j`.
   - Operadores C99 multi-buffer (ex.: `scar_frontend_wave_rep_morpheme_step_f32`): validar sobreposição parcial em **todos** os pares `writable × writable` **e** `writable × readonly` (com testes permanentes em `test_c99_phase0.c` Gate 19).

4. **Regras de Manutenção de Verificadores Estáticos em `verify_native_gates.sh`:**
   - Propriedades semânticas de C++20/CUDA (espaços de endereço, escapes, `phi`/`select`, `addrspacecast`, `ptrtoint`, chamadas, `atomicrmw`/`cmpxchg`, intrínsecos `nvvm`/`masked`/`vp`) DEVEM ser verificadas sobre **LLVM IR otimizado (`clang++ -std=c++20 -x cuda --cuda-gpu-arch=sm_80 --cuda-device-only -O2 -S -emit-llvm`)**, nunca via regex frágil sobre código-fonte C++.
   - Todo laço de ponto fixo (`while (changed)`) sobre o reticulado `(may_smem, may_non_smem)` DEVE manter transferências **estritamente monotônicas**: jamais emitir fallback `else mark_bits(lhs, 0, 1)` quando um operando SSA ainda está no fundo `(0, 0)` (envenena BBs invertidos e backedges de laços).
   - Sempre aplicar `strip_ir_comment` e `strip_quoted_strings` antes de varrer subcadeias, manter ERE estritamente POSIX (ex.: `[] \t)>}]`, `/^}/`, `/^[%{[]/`), e manter o catálogo 3-estados (`dry_symbol_catalog.md`) sem deriva, duplicatas ou Estado 1 com `< 3` ocorrências ativas.
   - **Regra de Rebaixamento no Catálogo DRY (`Estado 1 → Estado 2`):** sempre que uma refatoração DRY encapsular um helper Estado 1 dentro de um orquestrador único (ex.: `scar_zarr3_nd_validate_gpu_decode_args` dentro de `scar_zarr3_nd_prepare_gpu_plan`), fazendo suas ocorrências ativas caírem abaixo de `3×`, mova-o imediatamente para **Estado 2** em `dry_symbol_catalog.md` na mesma entrega (evita falha no verificador de subuso do Gate 3).

---

## 9. Invariantes Matemáticos & Armadilhas Adversariais Consolidadas (`25/25` Micro-Experimentos C11 — Exploração Matemática & Wave 5)

Toda evolução em `native/` DEVE respeitar as seguintes provas e contraexemplos verificados em micro-experimentos C11 isolados (`-Wall -Wextra -Werror -ffp-contract=off`):

1. **Imunidade Hardware DAZ no `2^E` (`scar_core_pow2_scales_from_amax_2e`):**
   - Jamais normalizar mantissas subnormais via multiplicação FP32 (`* 2^24`), que zera sob modo GPU DAZ em `2^-127` (`4.194.304×` de erro). Extrair o expoente de subnormais exclusivamente por contagem inteira de zeros à esquerda (`CLZ` portável C11/CUDA/Metal sobre `m23 != 0`).
2. **`Noble-8 QMC` Livre de Colisões XOR & Precipício `double`:**
   - Jamais colapsar índices `uint64_t` com `step ^ (step >> 32)` (gera `640/640` colisões) nem extrair constantes `Q64` via cast de `double` (perde `8..15` bits de período). Utilizar identidade Kronecker Split-Modular 128-bit com 24 constantes quadráticas irracionais ímpares de 128 bits (`0.000e+00` erro de toro até `2^63`).
3. **Simetria $\mathbb{Z}_2$ em `Gosset E8`/`D4` & Gating de `E8-MultiShell`:**
   - Jamais aplicar o codebook Lloyd–Max `{0.5625, 0.8125, 1.0625, 1.4375}` globalmente (regride `-0.522` a `-1.044 dB` em assimétricos/espinores e causa colapso `100%` em vácuo); manter `{0.50, 0.8125, 1.125, 1.625}` canônico e só habilitar Lloyd–Max sob gate de curtose (`kappa_4 <= 3.2 && p_low < 0.02`). Qualquer extensão de cascas `H_8`/`D4` deve preservar simetria antipodal exata ($u \in \mathcal{C} \iff -u \in \mathcal{C}$), sem romper retrocompatibilidade binária de containers publicados sem flag/versão explícita.
4. **Regularidade $C^5 \setminus C^6$ de $\psi_\tau$ & Monotonicidade Estrita:**
   - `Paper 0 Thm 3` ($\psi_\tau \in C^5 \setminus C^6$) é exato; jamais adicionar termo linear apenas no numerador ($\frac{\epsilon\tau^2 z + z^3}{\tau^2+|z|^3}$ inverte $\psi' < 0$ para $|z| > 3/(2\epsilon)$) nem usar $\psi_{\mathrm{hom}}$ (satura `2.85×` mais rápido). Toda curva endurecida deve satisfazer $\psi'(z) > 0\ \forall z \in \mathbb{R}$.
5. **Estabilidade de `Chunkwise WY`, `Cayley–Woodbury`, `m_8`, `MoS`, `V1`, `PPMI-1.5` & Metal `Dw > 4096`:**
   - **`Chunkwise WY`:** limitar `surp` / $\beta \in [0, 1]$ e `SCAR_WY_GAMMA_MAX_F32 = 1.0f` (`||L_m^{-1}||_inf <= 1.980` vs `7.40e36`), evitando inversão reversa $\gamma^{-64}$ quando $\gamma < 0.96$ (preferir replay forward de chunk).
   - **`Cayley–Woodbury`:** aplicar Strang palíndromo apenas se $\Delta t\|\Omega\|_F < 0.50$ e **sempre** acumular (`+=`) em `gu_tile` após zerar o buffer; contornar o Schur $2\times 2$ para solve direto $2r\times 2r$ quando rigidez $\mathcal{S}_t > 10^4$ (evita `||y|| = 2.511` em $\|\Omega\|=10^{16}$).
   - **Adjunto `m_8`:** nunca dar *stop-gradient* em `m_8` dentro de `T_eff = T_0 / (1 + cap_gain / (1 + 6 m_8))` (`53.30%` de erro e inversão de sinal); propagar $\partial T_{\mathrm{eff}}/\partial m_8$ com subgradiente simétrico de Clarke em empates.
   - **`MoS` & `Sinkhorn`:** em `D >= 1024`, $\kappa$ fixo `0.12` induz inanição de especialistas; escalar $\kappa_0(D) = \min(0.12, 0.50/\sqrt{D})$ (`scar_mos_scaled_kappa_f32`, já ativo nas Ondas 1–3; Dual-Cone `FWHT` reservado para versão explícita de layout). Em `scar_sinkhorn_rebasin_family`, retornar no-op em `M <= 1`, congelar `b0` como base de referência e aplicar **permutação bijetiva pura (`0.0-ULP`, sem média baricêntrica)** conjuntamente nos 6 buffers acoplados `(poles.d_poles, poles.d_vel, d_kg[0..E-1] & d_kg[E..2E-1], d_u_2bit, d_a_2bit, d_b_2bit)` após checar paridade dimensional `(E, D, mos_rank, d_target, d_in)` e não-nulidade.
   - **`V1` & `PPMI-1.5` & `0x00` & Metal `Dw > 4096`:** usar ridge **puramente escala-invariante** pós-pré-escala $2^E$ ($\lambda_{\mathrm{sc}} = 10^{-2}\operatorname{tr}(C_{\mathrm{sc}})/64$, **zero** termo aditivo não-escalado `+ 10^-8` para preservar subnormais `5.6e-41f` até `FLT_MAX`, com fallback diagonal Tikhonov em covariâncias não-PSD), projeção alternada `P_perp -> perp f_v -> RowUnit` (16 iterações) em `scar_corpus_ppmi.c` (`59.60% -> 0.000000%`), regra unificada `scar_core_vacuum_should_abstain_f32` em todos os backends, e caminho rápido `s_rot[4096]` (`Dw <= 4096`) + streaming `64`-float por SIMD-group (até `1024` floats) para `Dw > 4096` + cópia verbatim `Dw % 64 != 0` em `msl_uscar_v2_query_row_o1`.
6. **Segurança & Streaming (`Paper 3` / `Paper 0.1 v2` / `Paper 1b`):**
   - `CRC32` é $\mathbb{F}_2$-afim (não-criptográfico) — usar apenas como filtro estrutural rápido; autenticidade real exige AEAD (ChaCha20-Poly1305) + KEK off-FTL ratcheted + `F_FULLFSYNC`.
   - Jamais usar projeção bilateral em `W_fast` para unlearning (destrói `45%–99%` de memórias correlacionadas) nem âncora gênese rígida contra Boiling-Frog (`50%` FP em drift benigno); usar `W_fast` de Precisão Woodbury comutativa (`0.00%` colateral) + guarda `DualPH`, e `Branch C` em 2 estágios (Spatial-Sign + MP $q_{25}$ + TW) contra caudas pesadas Pareto (`0/100` FPR).
