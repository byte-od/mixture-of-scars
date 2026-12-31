# Catálogo DRY — PoC Qwen4 (Paper 2b) — `scar_qw4_shaders.metal` (Metal MSL Helpers)

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `POC6`** · **`129` Estado 1 + `13` Estado 2 = `142` símbolos (`0` Estado 3)**

### Estado 1 — Canônico Compartilhado (`>= 2` usos ativos)

| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `msl_atomic_sat_add_q15_u32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Acumulador CAS lock-free saturado Q15 `<= 1u << 30` (`ring_attn_q15` + `biorth_attn_q15` em `k_qw4_scache_mh_recall`) |
| `msl_qw4_rms_norm_2e_generic` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Template único `<IsDevice, InPtr, OutPtr>` RMS norm `2^E` bit-level FTZ-imune sem `eps` |
| `msl_qw4_rms_norm_2e_rx8_finish` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Epílogo `rx[8]` `2^E` RMSNorm (`msl_qw4_rms_norm_2e_generic<true>` e modos `14`/`15`) |
| `msl_qw4_bits_is_pos_finite` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Predicado bit-level `uint` positivo finito imune a AGX FTZ em subnormais `1e-42f` |
| `msl_qw4_bits_is_nonzero_finite` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Predicado bit-level `uint` não-zero finito imune a AGX FTZ em subnormais `1e-42f` |
| `msl_qw4_block_scale_bits` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Leitor bit-level `uint` de escala de bloco FP16/FP32 preservando subnormais `1e-42f` |
| `msl_qw4_fma_2e_bits` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Acumulador FMA `2^E` bit-level FTZ-imune `(au, bu) -> (acc_m, acc_e)` contra `(+Inf)+(-Inf)=NaN` e subnormais `1e-42f` |
| `msl_qw4_unit_row_2e_knorm_generic` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Template único `<IsDevice, SatL2 = false, VecPtr>` normalização `2^E` retornando `knorm_u32` empacotado 32-bit (`msl_qw4_unit_row_2e_generic` + `k_qw4_scache_mh_biorth_update`) |
| `msl_qw4_unit_row_2e_generic` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Template único `<IsDevice, SatL2 = false, VecPtr>` normalização unitária `2^E` delegando a `msl_qw4_unit_row_2e_knorm_generic` |
| `msl_qw4_resolve_gemv_slot` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Resolvedor indireto zero-copy de slot + multi-pool (`blob_base0..3` por `sl.pool_idx & 3u`) compartilhado por `prep_tiles`/`prep_tiles_blk64`/`prep_scar`/`block_gemv`/`block_gemv_hw16_impl`/`block_gemv_e8h`/`block_gemv_jrace4`/`resolve_gemm_chunk` |
| `msl_qw4_f16x4_to_f32x4_finite` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Conversão vetorial `ushort4` FP16 -> `float4` finito com máscara NaN/Inf (`k_qw4_raw_f16_gemv` + `k_qw4_raw_f16_gemv_1tg_row` + `k_qw4_raw_f16_gemm`) |
| `msl_qw4_raw_f16_epilogue` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Epílogo de soma `2^E` (`alpha`) + portas racionais $C^1$ (`raw`/`c1_logistic`/`c1_x_logistic`/`2*c1_logistic`) |
| `msl_qw4_deltanet_gate_params` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Cálculo exato `2^E` dos gates `(g_decay, beta)` de `Gated DeltaNet` |
| `msl_qw4_deltanet_conv_b1_elem` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Elemento causal Conv1d `B=1` race-free (`k_qw4_deltanet_conv` e `msl_qw4_deltanet_recur_b1_impl<true>`) |
| `MslQw4DnB1Sram` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Workspace TG-SRAM `3968 B` de recorrência `B=1` DeltaNet (`recur` e `conv_recur_fused`) |
| `msl_qw4_deltanet_recur_b1_impl` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Template único `<FusedConv>` de recorrência `B=1` DeltaNet (`recur` e `conv_recur_fused`) |
| `msl_qw4_so2_rotate_head_generic` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Template único de rotação planar `SO(2)` de cabeça (`device`/`threadgroup`) |
| `msl_qw4_prep_tile_elem_val_2e` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Pré-escalonamento `2^E` de coluna a partir de valor carregado (`prep_tile_elem_2e` e `hc_raw_act_prep_fused`) |
| `msl_qw4_prep_tile_elem_2e` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Pré-escalonamento `2^E` de coluna (com `FUSE_C1_GATE_MUL` opcional) |
| `msl_qw4_prep_scar_rank_dot_2e` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Produto interno `2^E` por posto `TA` (`prep_scar` e `hc_raw_act_prep_fused`) |
| `msl_qw4_prep_scar_finalize_z_2e` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Finalizador `2^E` de `z_scar`/`z_e` (`prep_scar` e `hc_raw_act_prep_fused`) |
| `msl_qw4_scan_tile_e_span` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Varredura SIMD32 única de amplitude `tile_e <= 64` + `SCAR_SCI2D_SUBFLAG_FP16_SCALES` |
| `msl_qw4_block_accum_2e` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Acumulador exato lento `2^E` por bloco |
| `msl_qw4_hw16_sum_f32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Redução soma 16-lane half-warp (`simd_shuffle_xor` `8,4,2,1`) compartilhada por `msl_qw4_dn_recur_batch_reg`, `msl_qw4_wfast_hw16_row_dot_f32`, `msl_qw4_block_gemv_hw16_impl` e `k_qw4_block_gemv_e8h` |
| `msl_qw4_hw16_or_u32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Redução bitwise OR 16-lane half-warp (`simd_shuffle_xor` `8,4,2,1`) compartilhada por `msl_qw4_block_gemv_hw16_impl`, `k_qw4_block_gemv_e8h`, `msl_qw4_wfast_hw16_row_dot_f32` e `msl_qw4_block_gemm_i4_sgm_impl` |
| `msl_qw4_fwht_inv_sqrt` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Fator de normalização FWHT-64/512/1024 |
| `msl_qw4_block_accum_hybrid` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Acumulador híbrido normal-range fast-path / fallback Law-7 `2^E` com `t_scale` pré-calculado |
| `msl_qw4_merge_fast_acc_2e` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Redução única `simd_sum(fast_acc)` + fusão em `(lane_m, lane_e)` apenas na `lane == 0u` compartilhada por `k_qw4_block_gemv` (`sub = 0..rps-1`) e `k_qw4_block_gemm` |
| `msl_qw4_block_finalize_row_2e` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Finalizador único de linha/token `fast_only` / `2^E` + `msl_unscale_row_2e_f32` |
| `msl_qw4_f32x4_is_fast_normal` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Predicado vetorial único de faixa normal `|x| ∈ {0} ∪ [2^-40, 2^40]` |
| `msl_qw4_raw_f16_vec4_chunk_step` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Passo híbrido 128-col normal-range / Law-7 `2^E` (usando `simd_min`, zero `simd_all`) |
| `msl_qw4_raw_f16_vec4_finalize` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Finalizador único de fusão `fast_acc + (row_m, row_e)` |
| `msl_qw4_map_ring_slot` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Mapeador único índice lógico -> slot global `ScarRingBank` nos 3 pontos de `k_qw4_scache_mh_recall` |
| `msl_qw4_map_biorth_slot_pref` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Mapeador $\mathcal{O}(1)$ (`all_full`) / busca binária `s_bpref[kb+1]` multi-bucket Biorth (`6p` + `6c`) |
| `msl_qw4_ring_load_f32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Leitor unificado FP32/FP16 `2^E` de `ring_k`/`ring_v` |
| `msl_qw4_ring_slot_score_sg` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Score SIMDgroup `2^E` FP32/FP16 de slot do `ScarRingBank` |
| `msl_qw4_resolve_gemm_chunk` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Resolvedor único de chunk/slot `ep.mode 0/1/2` (`k_qw4_block_gemm`, `k_qw4_block_gemm_i4_sgm` e `k_qw4_block_gemm_{e8h,jrace4}_small_b`) |
| `msl_qw4_col_spike_term_2e` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Acumulador `2^E` `COL_SPIKE_FP16` (`k_qw4_block_gemm` + `k_qw4_block_gemm_i4_sgm` hot/cold) |
| `msl_qw4_raw_f16_row_exact_2e` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Dot SIMD32 `2^E` exato FP16 bruto (`k_qw4_raw_f16_gemv_1tg_row` + `k_qw4_raw_f16_gemm` + `k_qw4_raw_f16_gemm_sgm` cold) |
| `msl_qw4_sgm_mma_step` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Template único `<MR, MT, MR_CAP, MT_CAP>` micro-step `simdgroup_matrix` com streaming de `ma` (`MT+1` regs; `<2,2>` em `raw_f16_gemm_sgm` + `6p`, `<2,4,4,4>`/`<4,4,4,4>` em `i4_sgm`) |
| `msl_qw4_sgm_subhalf_err` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Erro exato sub-half pré-scale FTZ-imune hoisted acima de `SCAR_MSL_ENABLE_SGM` (`msl_qw4_sgm_subhalf_err4` + `raw_f16_gemm_sgm` + `SCACHE_PREP_Q_SO2` + `6p`) |
| `msl_qw4_sgm_subhalf_err4` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Acumulador vetorial 4-lanes de erro sub-half hoisted acima de `SCAR_MSL_ENABLE_SGM` (`k_qw4_block_gemm_i4_sgm` + `k_qw4_raw_f16_gemm_sgm` `use_vec4`) |
| `msl_qw4_sgm_store` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Template único `<MR, MT, MR_CAP, MT_CAP>` store SRAM `simdgroup_float8x8` (`<2,2>` em `raw_f16_gemm_sgm` + `6p`, `<2,4,4,4>`/`<4,4,4,4>` em `i4_sgm`) |
| `msl_qw4_engram_fuse_stream` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Helper único por stream PLE/Engram (RMS + dot `2^E` + porta $C^1$ + `norm_conv`) |
| `msl_qw4_scache_add_q15_slot` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Helper único de reforço Q15 não-local com rampa `[4..16]` (`Ring` + `Biorth` + intra-chunk `d_intra_q15`) |
| `msl_qw4_scache_accum_cand_tile` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Helper único de acumulação V em tiles de 64 com máscara Law-7 `2^E` compartilhado em `k_qw4_scache_mh_recall` |
| `msl_qw4_scache_accum_slow_v_2e` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Helper único de fallback frio Law-7 `2^E` sobre `d_work` para canais marcados em `s_v_slow_mask` (`r_sc[17]` + denso em `k_qw4_scache_mh_recall`) |
| `msl_qw4_scale_dot_2e_f32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Escalador `2^E` `0.0-ULP` de produto interno |
| `msl_qw4_scale_dot_2e_knorm_f32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Escalador `2^E` Biorth fundindo `sc_biorth_knorm` 32-bit em `k_qw4_scache_score_precomp` e `k_qw4_scache_mh_recall` |
| `msl_qw4_simd32_dot_2e_exact_generic` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Template `<PtrA>` dot SIMD32 `2^E` exato FP32 |
| `msl_qw4_simd32_dot_2e_exact_f16_generic` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Template `<PtrA>` dot SIMD32 `2^E` exato FP16 |
| `msl_load_aligned_f32x4` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Overload 128-bit alinhado `float4` para `threadgroup`/`device` (`msl_qw4_simd32_dot_2e_tg_dev` + `msl_qw4_simd32_dot_2e_tg_dev_f16`) |
| `msl_qw4_simd32_dot_2e_tg_dev` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Template `<PtrA>` produto interno SIMD32 híbrido normal-range `float4` Lei 7/8 / exato `2^E` (`msl_qw4_ring_slot_score_sg` + `k_qw4_scache_score_precomp` + `k_qw4_scache_mh_recall`) |
| `msl_qw4_simd32_dot_2e_tg_dev_f16` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Template `<PtrA>` produto interno SIMD32 híbrido `float4`×`ushort4` + `2^E` FTZ-imune (`msl_qw4_ring_slot_score_sg` + `k_qw4_scache_score_precomp` + `k_qw4_scache_mh_recall`) |
| `msl_qw4_dn_recur_batch_reg` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Template `<SubShift>` (`4u`/`5u`) de recorrência DeltaNet residente em registradores `0` barreiras no loop `b` (`k_qw4_deltanet_recur_batch`) |
| `msl_qw4_wfast_dot_2e` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Template `<BPtr>` híbrido `float4` Lei 7/8 / exato `2^E` de produto interno `W_fast` (`k_qw4_scache_mh_update` + `k_qw4_scache_mh_recall`) |
| `msl_qw4_scache_load_v_elem` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Loader unificado Ring/Sink/Biorth de elemento `V` com `v_exp` |
| `msl_qw4_scache_read_score` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Template `<ChunkEn>` leitor unificado de score (`6c` e 100% read-only `6c_chunk`) |
| `msl_qw4_f16_bits_to_half_finite` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Sanitizador único `ushort -> half` finito (`NaN/Inf/-0.0h -> +0.0h`) compartilhado por `k_qw4_raw_f16_gemm_sgm` e `k_qw4_scache_score_precomp` |
| `msl_qw4_rms_apply_weight` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Epílogo único ponderado/sanitizado `RMSNorm 2^E` compartilhado pelos caminhos `rx[8]` e streaming de `msl_qw4_rms_norm_2e_generic` |
| `msl_qw4_f32_total_order_key` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Chave `uint` de ordem total IEEE-754 imune a AGX-DAZ (`-0.0f == +0.0f`, sentinela vazia `0u < key(-FLT_MAX)`) em `k_qw4_moe_route_tsallis15` |
| `msl_qw4_sanitize_f32x4` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Sanitizador componente-a-componente `float4` Lei 7 (`NaN -> 0.0f`, `±Inf -> ±FLT_MAX`) na recorrência `packed_float4` de `msl_qw4_deltanet_recur_b1_impl` (`k_qw4_deltanet_conv_recur_fused` + referência `k_qw4_deltanet_recur`) |
| `msl_qw4_fp16_fast_scale_f32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Escalador rápido `0.0-ULP` FTZ-imune de expoente `2^E` em `[-30, 30]` para FP16 finito (`msl_qw4_biorth_pair_cos_thread` + `msl_qw4_biorth_row_cos_dd` + `msl_qw4_biorth_verify_scan` + `k_qw4_scache_mh_biorth_update` + `msl_qw4_scache_accum_cand_tile`) |
| `msl_qw4_biorth_load_f32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Leitor unificado FP32/`2^E`-FP16 de `biorth_k`/`biorth_v` com expoente hoisted (`msl_qw4_biorth_pair_cos_thread` + `msl_qw4_biorth_row_cos_dd` + `msl_qw4_biorth_verify_scan` + `k_qw4_scache_mh_biorth_update`) |
| `msl_qw4_biorth_try_load_f32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Leitor único 1-load com checagem raw IEEE-754 non-finite FP32/`2^E`-FP16 (`pair_cos_thread`, `row_cos_dd`, `verify_scan`) |
| `msl_qw4_biorth_row_cos_dd` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Template `<UseSimd, QFromSlot>` de cosseno por linha 48-bit DD + fallback `2^E` (`local_scan` + `verify_scan`) |
| `msl_qw4_biorth_local_solve_tg` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Solucionador cooperativo TG in-place `k x k` (`k <= 16`) em `s_L16` `1 KiB` reusando `s_wp_g[16..47]` (`k_qw4_scache_mh_biorth_update`) |
| `Qw4BiorthWarpScan` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Resumo compacto 24 B por SIMDgroup (`k`, `dup`/`sup` slots+cos, `poison`) em SRAM (`msl_qw4_biorth_local_scan` + `msl_qw4_biorth_verify_scan` + `k_qw4_scache_mh_biorth_update`) |
| `msl_qw4_biorth_verify_scan` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Template `<UseSimd>` coalescido 32× paralelo da verificação preguiçosa `4b` retornando `v_status` TG-uniforme (`0` WAR race, merge in-place em `s_wp_idx`/`s_wp_g`, `k_qw4_scache_mh_biorth_update`) |
| `msl_qw4_scache_load_meta_prefix` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Loader unificado de metadados de bancos + prefix-sum Biorth in-place em `s_bpref` (`-512 B` SRAM, `6p` + `6c` + `6c_chunk`) |
| `msl_qw4_scache_load_active_set` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Template `<ChunkEn>` carregador 1-passo (`n_tot<=4352`) / filtro exato 2-passos (`4352<n_tot<=10312`) em `r_sc[17]` (`6c` + `6c_chunk`) |
| `msl_qw4_scache_reg_tsallis15_accum` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Bisseção `Tsallis-1.5` residente em registradores + Q15 + compactação SIMD + acumulação V em tiles (`6c` + `6c_chunk`) |
| `msl_qw4_scache_apply_wfast_gist` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Epílogo único de gist associativo `W_fast` com `msl_qw4_simd32_unit_row_2e` + matvec coalescido half-warp 16-lane (`6c` + `6c_chunk`) |
| `msl_qw4_simd32_unit_row_2e` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Template `<SrcPtr, DstPtr>` (+ overload in-place) normalização unitária `2^E` SIMD32 sem barreiras internas nem escrita Pass-1 morta (AGX-FTZ & DD exato, `6a` + `msl_qw4_scache_apply_wfast_gist`) |
| `msl_qw4_simd32_biorth_route_bucket_tg` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Roteamento Walsh–Rademacher `H_8` SIMD32 sem barreiras internas compartilhado por `6a` e `6b` (paridade exata chunked/single-token) |
| `Qw4LatLutSmem` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | União `2 KiB` `0.0-ULP` em SRAM (`char4 e8_2x[512]` / `char4 d4_q[256]` / `ushort e8h_u16[1024]` / `uint4 e8h_u4[128]`) |
| `msl_qw4_round_clamp_lat_i4` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Arredondador inteiro UB-safe `[-8..+8]` para carga da LUT `E8`/`D4` em SRAM (`msl_qw4_init_lat_lut_smem`) |
| `msl_qw4_init_lat_lut_smem` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Inicializador cooperativo de `Qw4LatLutSmem` (`0` leituras/`0` barreiras em `INT4_BLK64`; `block_gemv` + `block_gemv_jrace4` + `block_gemm` + `i4_sgm`) |
| `msl_qw4_d4_unpack_quad_f32x4` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Desempacotador `0.0-ULP` de quadra `D4 VQ4` via `Qw4LatLutSmem` (`d4_quad_dot` + `block_gemm` + `i4_sgm`) |
| `msl_qw4_e8_octad_dot_f32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Produto interno FMA-fundido `0.0-ULP` de octeto `Gosset E8`/`E8-MS`/`Twisted-E8` via `Qw4LatLutSmem` (`msl_qw4_block_sub4_dot` + `msl_qw4_block_sub4_dot_twisted_gemv`) |
| `msl_qw4_block_sub4_dot` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Dot unificado 16-colunas `INT4_BLK64`/`GOSSET_E8`/`E8H_12B`/`E8H_14B_PURE`/`D4_VQ4` compartilhado por `k_qw4_block_gemv` e `msl_qw4_block_sub4_dot_direct` |
| `msl_qw4_scar_tb_val_f32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Extrator único de peso `TB[r,k]` (`2-bit` ou `INT4_SCAR`) |
| `msl_qw4_scar_add_term_2e` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Acumulador `2^E` de termo de cicatriz (`2-bit`/`INT4_SCAR`) |
| `msl_qw4_col_spikes_accum_row_2e` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Loop `2^E` unificado `COL_SPIKE_FP16` |
| `msl_qw4_e8_unpack_octad_f32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Desempacotador sobrecarregado de octeto `Gosset E8` para `float[8]` (`Qw4LatLutSmem*` SRAM e `device const float4*` vetorizado) |
| `msl_qw4_twisted_decode_octad_f32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Template único decodificador de octeto `Twisted-E8` (`Dual`/`Race4`/`Triple`/`JointRace4`) compartilhado por `embed_lookup`, `block_gemm`, `block_sub4_dot_direct` e `i4_sgm` |
| `msl_qw4_e8h_sram_octad_f32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Decodificador branchless algébrico SRAM `Construction-A E8H` (`7/8/9`) via `Qw4LatLutSmem.e8h_u16` (`4×` menos BW SRAM, fail-closed `0xFFFFu`) |
| `msl_qw4_e8h_octad_dot_f32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Produto interno SRAM `0.5f`-escalado `Construction-A E8H` (`7/8/9`, `msl_qw4_block_sub4_dot` e `msl_qw4_block_sub4_dot_twisted_gemv`) |
| `msl_qw4_e8h_pack_octad_f32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Desempacotador algébrico branchless de octeto `Construction-A E8H` (`uint16 -> float4 a,b`) compartilhado por `msl_qw4_e8h_sram_octad_f32` e `msl_qw4_e8h_octad_dot_f32` |
| `msl_qw4_int4_dot16_u2` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Produto escalar `INT4_BLK64` 16-elementos *word-streamed* `4-GPR` FMA 4-wide (`msl_qw4_block_sub4_dot` + `msl_qw4_block_gemv_hw16_impl` + `k_qw4_block_gemv_i4_wide`) |
| `msl_qw4_raw_f16_x_all_normal_tg` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Verificador cooperativo TG-uniforme de faixa normal `x_in` compartilhado por `k_qw4_raw_f16_gemv` e `k_qw4_raw_f16_gemv_1tg_row` |
| `msl_qw4_extra_accum_hybrid` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Acumulador híbrido normal-range / Law-7 `2^E` para `INT4_SCAR`/`2-bit` e `COL_SPIKE_FP16` em `k_qw4_block_gemv` |
| `msl_qw4_repair_ind_reset` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Zerador zero-TG de slot indireto `repair_ind[0..2]` compartilhado por `k_qw4_gemv_prep_tiles`, `k_qw4_gemv_prep_tiles_blk64` e `k_qw4_hc_raw_act_prep_fused` |
| `msl_qw4_repair_ind_arm` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Armador atômico de fallback frio Law-7 `2^E` via `repair_ind` (`rows, gy` -> `rep_gx` interno) compartilhado por `msl_qw4_block_gemv_hw16_impl`, `k_qw4_block_gemv_i4_wide`, `k_qw4_block_gemv_e8h` e `k_qw4_block_gemv_jrace4` |
| `SCAR_MSL_QW4_FAST_TERM_MIN_BITS` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Limite inferior `2^-101` (`0x0D000000u`) FTZ-imune de termo/soma no fast-path `B=1` (`msl_qw4_fast_term_accum_or_repair` + `msl_qw4_fast_store_row_or_repair`) |
| `SCAR_MSL_QW4_FAST_TERM_MAX_BITS` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Limite superior `2^+97` (`0x70000000u`) anti-overflow de termo no fast-path `B=1` (`msl_qw4_fast_term_accum_or_repair` + `msl_qw4_fast_store_row_or_repair`) |
| `msl_qw4_fast_term_accum_or_repair` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Acumulador normal-range `[2^-101, 2^+97]` armando `need_repair` para fallback indireto `2^E` (`msl_qw4_fast_int4_scar_tb_accum`, `msl_qw4_fast_col_spikes_accum` e `msl_qw4_small_b_i4_tg_tile`) |
| `msl_qw4_fast_store_row_or_repair` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Epílogo leve de desquantização bilateral com guarda FTZ/cancelamento (`|row_sum| >= 2^-66`) compartilhado pelos fast-paths `B=1` e `small_b` (`i4`, `e8h`, `jrace4`) |
| `msl_qw4_fast_gemv_grid_fits_u32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Guarda unificada de endereçamento 32-bit, cobertura single-shot opcional (`require_single_shot = true`) e alinhamento Law-8 compartilhada pelos fast-paths `B=1` e `small_b` |
| `msl_qw4_block_gemv_hw16_impl` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Template `<HwKind>` single-shot 16-lane half-warp `0 B` SRAM (`INT4` sub4 `uint2` / `INT4_SCAR` / `HwKind=3u` standalone `maxTG=1024`) com fallback frio zero-TG `repair_ind` |
| `msl_qw4_twisted_load_sub4_codes` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Carregador de códigos `p1`/`p2`/`p3`/`rot16` `Twisted-E8` (`3..6`) com fast-skip compartilhado por `block_gemv`, `block_gemm`, `block_sub4_dot_direct` e `i4_sgm` |
| `msl_qw4_block_sub4_dot_twisted_gemv` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Dot `Twisted-E8` (`3..6`) e `HOLO4_E8H_14B` (`8`) 16-colunas por dualidade ortogonal sobre planos não-escalados `Q_pl^T x` em `k_qw4_block_gemv` |
| `msl_qw4_block_sub4_dot_direct` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Dot unificado direto 16-colunas para todos os codecs `0..9` (zero planos `x_rot` extras), compartilhado por `k_qw4_block_gemm` slow e `k_qw4_block_gemm_i4_sgm` Step C |
| `msl_qw4_ld_u16` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | `MSL` | Leitor MSL desalinhamento-seguro de `uint16_t` LE (`Lei 8`) |
| `msl_qw4_biorth_local_scan` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | `MSL` | Template `<UseSimd>` unificado (1-passo normal + fallback $2^E$) de varredura streaming Dedup + Supersede + Top-16 sobre todos `m in [0..bc)` em `k_qw4_scache_mh_biorth_update` |
| `msl_qw4_scache_wfast_blend_cell` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | Metal | Mistura escalar `W_fast` + fallback Law-7 `2^E` (`msl_qw4_wfast_dot_2e`) compartilhada pelos caminhos rápido e escalar de `msl_qw4_scache_apply_wfast_gist` |
| `msl_qw4_wfast_hw16_row_dot_f32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | Metal | Produto interno coalescido `float4` de 16 lanes em linha `W_fast` compartilhado por `msl_qw4_scache_apply_wfast_gist` e `k_qw4_scache_mh_update` |
| `SCAR_MSL_QW4_FAST_CANCEL_MIN_BITS` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | Metal | Piso `2^-66` (`0x1E800000u`) de guarda de cancelamento/FTZ compartilhado por `msl_qw4_fast_store_row_or_repair` e epílogo rápido `msl_qw4_block_gemm_i4_sgm_impl` |
| `msl_qw4_sgm_epilogue_scar_2e_cell` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | Metal | Fallback exato `2^E` de célula scar+spike do epílogo SGM compartilhado pelos ramos cooperativo (`k_tot<=16`) e `k_tot>16` de `msl_qw4_block_gemm_i4_sgm_impl` |
| `SCAR_MSL_SGM_W_STRIDE` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | Metal | Stride `72u` livre de bank-conflict para tiles `W`/`X` de `Qw4SgmI4Smem` e `msl_qw4_block_gemm_i4_sgm_impl` |
| `SCAR_MSL_SGM_OUT_STRIDE` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | Metal | Stride `68u` (`17408 B <= 18432 B`) de saída epílogo para `Qw4SgmI4Smem` e `msl_qw4_block_gemm_i4_sgm_impl` |
| `Qw4SgmI4Smem` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | Metal | União `18,432 B` (`wx` / `epi.out + z_sp4`) compartilhada por `Qw4SgmTgMem<HasScarOrSp>` e `msl_qw4_block_gemm_i4_sgm_impl` |
| `Qw4SgmTgMem` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | Metal | Bloco `threadgroup` parametrizado (`<true>`/`<false>`) compartilhado por `k_qw4_block_gemm_i4_sgm` e `k_qw4_block_gemm_i4_sgm_base` |
| `msl_qw4_block_gemm_i4_sgm_impl` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | Metal | Template único SGM `template <bool HasScarOrSp>` compartilhado por `k_qw4_block_gemm_i4_sgm` (`<true>`) e `k_qw4_block_gemm_i4_sgm_base` (`<false>`) |
| `msl_qw4_scache_unit_k_blocks` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | Metal | Normalizador unitário TG-uniforme `template <bool IsDevice, typename DstPtr>` de `k_phase0` compartilhado pelos ramos SRAM (`s_ku`) e device (`ku_kv`) de `k_qw4_scache_mh_update` |
| `msl_qw4_int4_unpack16_u2` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Desempacotador `INT4_BLK64` 16-nibbles via `uint2` + `extract_bits` compartilhado por `k_qw4_block_gemm` e `msl_qw4_small_b_i4_tg_tile` |
| `msl_qw4_repair_ind_arm_gemm` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Armador atômico de fallback frio Law-7 `2^E` para grade universal `k_qw4_block_gemm` (`SCAR_QW4_GEMM_ROWS_PER_TG = 4u`, compartilhado por `i4`/`i4_scar`/`e8h`/`jrace4` `small_b`) |
| `msl_qw4_small_b_scan_tmax_tg` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Varredura cooperativa TG-uniforme de `s_tmax[0..7]` por token com isolamento Law-7 (compartilhada por `i4`, `e8h` e `jrace4` `small_b`) |
| `msl_qw4_small_b_load_sx_tile_tg` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Carregador cooperativo `<TCap, NumPlanes=1u>` 128-threads de `blk64` pré-escalado em `s_x` (compartilhado por `i4`, `e8h` e `jrace4` `NumPlanes=5`) |
| `msl_qw4_o8_sum_f32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Redução soma 8-lane octad (`3` shuffles, `0` SRAM) compartilhada por `msl_qw4_small_b_e8h_tg_tile` e `msl_qw4_small_b_jrace4_tg_tile` |
| `msl_qw4_o8_or_u32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Redução bitwise OR 8-lane octad (`3` shuffles, `0` SRAM) compartilhada por `msl_qw4_small_b_e8h_tg_tile` e `msl_qw4_small_b_jrace4_tg_tile` |
| `msl_qw4_small_b_i4_tg_tile` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Driver interno cooperativo `32 rows/TG` `2 KiB` `s_x4` `INT4_BLK64` (+`INT4_SCAR`/`COL_SPIKE`) para `TCap ∈ {4u, 8u}` |
| `msl_qw4_block_gemm_i4_small_b_impl` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Template `<HasScarOrSp>` compartilhado por `k_qw4_block_gemm_i4_small_b` e `k_qw4_block_gemm_i4_scar_small_b` |
| `msl_qw4_small_b_e8h_tg_tile` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Driver interno cooperativo `16 rows/TG` `2 KiB` `s_x4` `E8H_12B`/`E8H_14B_PURE` MoE agrupado para `TCap ∈ {4u, 8u}` |
| `msl_qw4_small_b_jrace4_tg_tile` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Driver interno cooperativo `16 rows/TG` 5-planos `s_x5_4` `JOINT_RACE4_E8` MoE agrupado para `TCap ∈ {4u, 8u}` |
| `msl_qw4_raw_f16_gemm_vec4_fast` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Template `<TCap>` zero-spill unrolled `float4 fast_acc4` (`<4u>`/`<SCAR_QW4_RAW_GEMM_TM>`, `0.0-ULP == k_qw4_raw_f16_gemv`) em `k_qw4_raw_f16_gemm` |
| `msl_qw4_wfast_sv_2e_f32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Passo exato Law-7 `2^E` `lr * (vo - p)` compartilhado por `k_qw4_scache_mh_update` (`6a`) e `k_qw4_scache_wfast_chunk_rows` (`6a-2`) |
| `msl_qw4_wfast_axpy_f32x4` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Atualização rank-1 `float4` `alpha_u * wf4 + sv_v * ku4` com fallback Law-7 `2^E` compartilhada por `6a` e `6a-2` |
| `msl_qw4_scache_compute_surp_tg` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Redução cooperativa `2^E` `3-sum` de surpresa `W_fast` per-head + global compartilhada por `6a` (`DirectV=false`) e `6a-3` (`DirectV=true`) |

### Estado 2 — Uso Único em Header/Shader Compartilhado (`<= 1` consumidor ativo)

| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `msl_tg_reduce_sum_uint` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | Redução cooperativa soma `uint` Law-3 uniforme para busca binária paralela `elastic_evict` em `k_qw4_scache_mh_update` |
| `msl_qw4_f16x4_is_fast_normal` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | Predicado `ushort4` FP16 fast-normal, `1×` em `msl_qw4_simd32_dot_2e_tg_dev_f16` |
| `msl_qw4_e8h_u2_octad_dot_f32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | Produto interno 4-wide FP32 `E8H` via `uint2` `8 KiB` L1D + 3-op `scar_core_e8h_hamming84_mask`, `1×` em `k_qw4_block_gemv_e8h` |
| `msl_qw4_e8h_u2_unpack_h4` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | Desempacotador `0.0-ULP` `uint2` `8 KiB` L1D -> `half4x2` `E8H` + 3-op `scar_core_e8h_hamming84_mask` + `half_sc`, `1×` em `msl_qw4_block_gemm_i4_sgm_impl` |
| `msl_qw4_d4_quad_dot_f32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | Produto interno `0.0-ULP` de quadra `D4 VQ4` via `msl_qw4_d4_unpack_quad_f32x4`, `1×` em `msl_qw4_block_sub4_dot` |
| `msl_top8_margin_tg_top8` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | Fusão SRAM Top-8 por TG da Stage 1 (`<= 512` valores, `0` varredura DRAM), `1×` em `k_qw4_tsallis15_stage3` |
| `msl_qw4_fast_int4_scar_tb_accum` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | Acumulador `INT4_SCAR` em faixa normal (`lane_stride=16`), `1×` em `msl_qw4_block_gemv_hw16_impl` |
| `msl_qw4_fast_col_spikes_accum` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | Acumulador `COL_SPIKE_FP16` em faixa normal (`lane_stride=16`), `1×` em `msl_qw4_block_gemv_hw16_impl` |
| `msl_qw4_biorth_pair_cos_thread` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | Cosseno unitário 48-bit DD + `2^E` Law-7 entre 2 slots armazenados, `1×` em `msl_qw4_biorth_local_solve_tg` |
| `msl_qw4_e8h_u2_unpack_f4` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | Desempacotador direto FP32 `uint2` `8 KiB` L1D + 3-op `RM(1,3)` sem round-trip `half4`, `1×` em `msl_qw4_small_b_e8h_tg_tile` |
| `msl_qw4_q4_sum_f32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | Redução soma 4-lane quad (`2` shuffles, `0` SRAM), `1×` em `msl_qw4_small_b_i4_tg_tile` |
| `msl_qw4_q4_or_u32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | Redução bitwise OR 4-lane quad (`2` shuffles, `0` SRAM), `1×` em `msl_qw4_small_b_i4_tg_tile` |
| `msl_qw4_wfast_axpy_f32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | Atualização escalar Law-7 `2^E` `alpha_u * wf + sv * ku`, `1×` no ramo escalar de `k_qw4_scache_mh_update` |

### Estado 3 — Dívida DRY Aberta

- **0 itens.**
