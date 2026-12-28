# Catálogo DRY — PoC Qwen4 (Paper 2b) — `scar_qw4_internal.h`, `scar_qw4_shaders.metal`, `scar_qw4_test_fixture.h` & `scar_qw4_math.inc` (GPU ABI)

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `POC4`** · **`188` Estado 1 + `13` Estado 2 = `201` símbolos (`0` Estado 3)**

### Estado 1 — Canônico Compartilhado (`>= 2` usos ativos)

| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `scar_qw4_biorth_fallback_g2_f64` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Wrapper FP64 `float-cast-overflow`-safe (`scar_isfinite_f64` + `\|g\| < 1.0` pré-cast `float`) para `!ginv_ok` Biorth |
| `SCAR_QW4_ELEM_MODE_RMS_2E` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `0u` de `k_qw4_elem_op` (`2^E` RMS) |
| `SCAR_QW4_ELEM_MODE_C1_GATE_MUL` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `1u` de `k_qw4_elem_op` (porta $C^1$ MoE) |
| `SCAR_QW4_ELEM_MODE_RES_ADD` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `2u` de `k_qw4_elem_op` (soma residual HC) |
| `SCAR_QW4_ELEM_MODE_MOE_ACCUM` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `3u` de `k_qw4_elem_op` (acumulação Top-K + shared) |
| `SCAR_QW4_ELEM_MODE_HC_COLLAPSE` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `4u` de `k_qw4_elem_op` (colapso médio HC) |
| `SCAR_QW4_ELEM_MODE_SCACHE_FINISH` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `5u` de `k_qw4_elem_op` (injeção `.uscar` + porta Q) |
| `SCAR_QW4_ELEM_MODE_HC_CONTRACT` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `6u` de `k_qw4_elem_op` (contração $2^E$ HC) |
| `SCAR_QW4_ELEM_MODE_QSA_DEINTERLEAVE` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `7u` de `k_qw4_elem_op` (deinterleave Q+gate) |
| `SCAR_QW4_ELEM_MODE_USCAR_CAP_OBS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `8u` de `k_qw4_elem_op` (captura Online RRR) |
| `SCAR_QW4_ELEM_MODE_DN_PREP_QK` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `9u` de `k_qw4_elem_op` (normalização `SatL2` Q/K + `rsqrt(kd)` DeltaNet hoisted) |
| `SCAR_QW4_ELEM_MODE_SCACHE_PREP_Q_SO2` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `10u` de `k_qw4_elem_op` (empacotamento + rotação `SO(2)` de `Q` em `d_work_d` preservando `q_raw`) |
| `scar_core_qw4_pack_rms_aux0` | `native/include/ai/poc/scar_qw4_math.inc` | All | Empacotador retrocompatível `(has_w, skip_rms, apply_z_gate, row_stride)` em `ep.aux0` |
| `scar_core_qw4_rms_aux0_has_w` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator `has_w` de `ep.aux0` |
| `scar_core_qw4_rms_aux0_skip_rms` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator `skip_rms` de `ep.aux0` |
| `scar_core_qw4_rms_aux0_apply_z_gate` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator `apply_z_gate` de `ep.aux0` |
| `scar_core_qw4_rms_aux0_row_stride` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator `row_stride` explícito por token de `ep.aux0` |
| `SCAR_QW4_ENGRAM_FLAG_HAS_CONV` | `native/include/ai/poc/scar_qw4_math.inc` | All | Bit `0x01u` de `ScarGpuEngramFuseParams.flags` |
| `SCAR_QW4_ENGRAM_FLAG_HAS_NORM_KEY` | `native/include/ai/poc/scar_qw4_math.inc` | All | Bit `0x02u` de `ScarGpuEngramFuseParams.flags` |
| `SCAR_QW4_ENGRAM_FLAG_HAS_NORM_QUERY` | `native/include/ai/poc/scar_qw4_math.inc` | All | Bit `0x04u` de `ScarGpuEngramFuseParams.flags` |
| `SCAR_QW4_ENGRAM_FLAG_HAS_NORM_CONV` | `native/include/ai/poc/scar_qw4_math.inc` | All | Bit `0x08u` de `ScarGpuEngramFuseParams.flags` |
| `SCAR_QW4_ENGRAM_FLAG_BATCH_CONV_ONLY` | `native/include/ai/poc/scar_qw4_math.inc` | All | Bit `0x10u` de `ScarGpuEngramFuseParams.flags` para Fase 2 causal stackless em lote `k_qw4_engram_fuse` |
| `scar_qw4_validate_and_build_routed_slot` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Validador Law-1 e construtor único de `ScarGpuMoeExpertSlot` |
| `SCAR_METAL_MOE_MAX_POOLS` | `native/include/ai/poc/scar_qw4_internal.h` | ObjC++ | Teto canônico `4u` de buffers de pool GPU Multi-Pool S3-FIFO MoE (`<= 4 × 2 GiB`) |
| `msl_atomic_sat_add_q15_u32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Acumulador CAS lock-free saturado Q15 `<= 1u << 30` (`ring_attn_q15` + `biorth_attn_q15` em `k_qw4_scache_mh_recall`) |
| `msl_qw4_rms_norm_2e_generic` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Template único `<IsDevice, InPtr, OutPtr>` RMS norm `2^E` bit-level FTZ-imune sem `eps` |
| `msl_qw4_bits_is_pos_finite` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Predicado bit-level `uint` positivo finito imune a AGX FTZ em subnormais `1e-42f` |
| `msl_qw4_bits_is_nonzero_finite` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Predicado bit-level `uint` não-zero finito imune a AGX FTZ em subnormais `1e-42f` |
| `msl_qw4_block_scale_bits` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Leitor bit-level `uint` de escala de bloco FP16/FP32 preservando subnormais `1e-42f` |
| `msl_qw4_fma_2e_bits` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Acumulador FMA `2^E` bit-level FTZ-imune `(au, bu) -> (acc_m, acc_e)` contra `(+Inf)+(-Inf)=NaN` e subnormais `1e-42f` |
| `msl_qw4_unit_row_2e_knorm_generic` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Template único `<IsDevice, SatL2 = false, VecPtr>` normalização `2^E` retornando `knorm_u32` empacotado 32-bit (`msl_qw4_unit_row_2e_generic` + `k_qw4_scache_mh_biorth_update`) |
| `msl_qw4_unit_row_2e_generic` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Template único `<IsDevice, SatL2 = false, VecPtr>` normalização unitária `2^E` delegando a `msl_qw4_unit_row_2e_knorm_generic` |
| `msl_qw4_resolve_gemv_slot` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Resolvedor indireto de slot + multi-pool (`blob_base0..3` por `sl.pool_idx & 3u`) compartilhado pelos kernels GEMV/GEMM Qw4 (`prep_tiles`/`prep_tiles_blk64`/`prep_scar`/`block_gemv`/`block_gemm`) |
| `msl_qw4_f16x4_to_f32x4_finite` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Conversão vetorial `ushort4` FP16 -> `float4` finito com máscara NaN/Inf (`k_qw4_raw_f16_gemv` + `k_qw4_raw_f16_gemm`) |
| `msl_qw4_raw_f16_epilogue` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Epílogo de soma `2^E` (`alpha`) + portas racionais $C^1$ (`raw`/`c1_logistic`/`c1_x_logistic`/`2*c1_logistic`) |
| `msl_qw4_deltanet_gate_params` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Cálculo exato `2^E` dos gates `(g_decay, beta)` de `Gated DeltaNet` |
| `msl_qw4_so2_rotate_head_generic` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Template único de rotação planar `SO(2)` de cabeça (`device`/`threadgroup`) |
| `msl_qw4_prep_tile_elem_2e` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Pré-escalonamento `2^E` de coluna |
| `msl_qw4_scan_tile_e_span` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Varredura SIMD32 única de amplitude `tile_e <= 64` + `SCAR_SCI2D_SUBFLAG_FP16_SCALES` |
| `msl_qw4_block_accum_2e` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Acumulador exato lento `2^E` por bloco |
| `msl_qw4_f16_to_f32_finite` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Conversão escalar hardware `ushort` FP16 -> `float` finito (zera NaN/Inf, fallback subnormal AGX-FTZ-seguro, `12×` nos kernels `k_qw4_*`) |
| `msl_qw4_fwht_inv_sqrt` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Fator de normalização FWHT-64/512/1024 |
| `msl_qw4_block_accum_hybrid` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Acumulador híbrido normal-range fast-path / fallback Law-7 `2^E` com `t_scale` pré-calculado |
| `msl_qw4_merge_fast_acc_2e` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Redução única `simd_sum(fast_acc)` + fusão em `(lane_m, lane_e)` apenas na `lane == 0u` compartilhada por `k_qw4_block_gemv` (`sub = 0..rps-1`) e `k_qw4_block_gemm` |
| `msl_qw4_block_finalize_row_2e` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Finalizador único de linha/token `fast_only` / `2^E` + `msl_unscale_bilateral_2e_f32` |
| `msl_qw4_f32x4_is_fast_normal` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Predicado vetorial único de faixa normal `|x| ∈ {0} ∪ [2^-40, 2^40]` |
| `msl_qw4_raw_f16_vec4_chunk_step` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Passo híbrido 128-col normal-range / Law-7 `2^E` (usando `simd_min`, zero `simd_all`) |
| `msl_qw4_raw_f16_vec4_finalize` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Finalizador único de fusão `fast_acc + (row_m, row_e)` |
| `msl_qw4_map_ring_slot` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Mapeador único índice lógico -> slot global `ScarRingBank` nos 3 pontos de `k_qw4_scache_mh_recall` |
| `msl_qw4_map_biorth_slot_pref` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Mapeador $\mathcal{O}(1)$ (`all_full`) / busca binária `s_bpref[kb+1]` multi-bucket Biorth (`6p` + `6c`) |
| `msl_qw4_ring_load_f32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Leitor unificado FP32/FP16 `2^E` de `ring_k`/`ring_v` |
| `msl_qw4_ring_slot_score_sg` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Score SIMDgroup `2^E` FP32/FP16 de slot do `ScarRingBank` |
| `msl_qw4_resolve_gemm_chunk` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Resolvedor único de chunk/slot `ep.mode 0/1/2` (`k_qw4_block_gemm` + `k_qw4_block_gemm_i4_sgm`) |
| `msl_qw4_col_spike_term_2e` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Acumulador `2^E` `COL_SPIKE_FP16` (`k_qw4_block_gemm` + `k_qw4_block_gemm_i4_sgm` hot/cold) |
| `msl_qw4_raw_f16_row_exact_2e` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Dot SIMD32 `2^E` exato FP16 bruto (`k_qw4_raw_f16_gemm` + `k_qw4_raw_f16_gemm_sgm` cold) |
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
| `msl_qw4_f32_scale_pow2_f32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Escalador `0.0-ULP` inteiro puro AGX-FTZ-imune por expoente `2^e` (`e ∈ [-254, +254]`, zero multiply FP32, hoisted acima de `SCAR_MSL_ENABLE_SGM`) em `SCACHE_PREP_Q_SO2` e `6p` |
| `msl_qw4_fp16_fast_scale_f32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Escalador rápido `0.0-ULP` FTZ-imune de expoente `2^E` em `[-30, 30]` para FP16 finito (`msl_qw4_biorth_parallel_chol_trsm` + `k_qw4_scache_mh_biorth_update` + `msl_qw4_scache_accum_cand_tile` `8×`) |
| `msl_qw4_biorth_load_f32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Leitor unificado FP32/`2^E`-FP16 de `biorth_k`/`biorth_v` com expoente hoisted (`msl_qw4_biorth_parallel_chol_trsm` + `k_qw4_scache_mh_biorth_update` `9×`) |
| `msl_qw4_biorth_parallel_chol_trsm` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Cholesky right-looking paralelo `b_stride=bmax` + fast-path DD Lei 7 + TRSM in-place em `ginv_h` + `BIORTH_FP16` (`bk_u16`/`bke_h` via `msl_qw4_biorth_load_f32`, `2×` em `k_qw4_scache_mh_biorth_update`) |
| `msl_qw4_scache_load_meta_prefix` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Loader unificado de metadados de bancos + prefix-sum Biorth in-place em `s_bpref` (`-512 B` SRAM, `6p` + `6c` + `6c_chunk`) |
| `msl_qw4_scache_load_active_set` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Template `<ChunkEn>` carregador 1-passo (`n_tot<=4352`) / filtro exato 2-passos (`4352<n_tot<=10312`) em `r_sc[17]` (`6c` + `6c_chunk`) |
| `msl_qw4_scache_reg_tsallis15_accum` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Bisseção `Tsallis-1.5` residente em registradores + Q15 + compactação SIMD + acumulação V em tiles (`6c` + `6c_chunk`) |
| `msl_qw4_scache_apply_wfast_gist` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Epílogo único de gist associativo `W_fast` com `msl_qw4_simd32_unit_row_2e` + matvec coalescido half-warp 16-lane (`6c` + `6c_chunk`) |
| `msl_qw4_simd32_unit_row_2e` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Template `<VecPtr>` normalização unitária `2^E` SIMD32 sem barreiras internas (AGX-FTZ & DD exato, `6a` + `msl_qw4_scache_apply_wfast_gist`) |
| `msl_qw4_simd32_biorth_route_bucket_tg` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Roteamento Walsh–Rademacher `H_8` SIMD32 sem barreiras internas compartilhado por `6a` e `6b` (paridade exata chunked/single-token) |
| `Qw4LatLutSmem` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | União `2 KiB` `0.0-ULP` em SRAM (`char4 e8_2x[512]` / `char4 d4_q[256]` / `ushort e8h_u16[1024]` / `uint4 e8h_u4[128]`) |
| `msl_qw4_round_clamp_lat_i4` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Arredondador inteiro UB-safe `[-8..+8]` para carga da LUT `E8`/`D4` em SRAM (`msl_qw4_init_lat_lut_smem`) |
| `msl_qw4_init_lat_lut_smem` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Inicializador cooperativo de `Qw4LatLutSmem` (`0` leituras/`0` barreiras em `INT4_BLK64`; `block_gemv` + `block_gemm` + `i4_sgm`) |
| `msl_qw4_d4_unpack_quad_f32x4` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Desempacotador `0.0-ULP` de quadra `D4 VQ4` via `Qw4LatLutSmem` (`d4_quad_dot` + `block_gemm` + `i4_sgm`) |
| `msl_qw4_e8_octad_dot_f32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Produto interno FMA-fundido `0.0-ULP` de octeto `Gosset E8`/`E8-MS`/`Twisted-E8` via `Qw4LatLutSmem` (`msl_qw4_block_sub4_dot` + `msl_qw4_block_sub4_dot_twisted_gemv`) |
| `msl_qw4_block_sub4_dot` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Dot unificado 16-colunas `INT4_BLK64`/`GOSSET_E8`/`E8H_12B`/`E8H_14B_PURE`/`D4_VQ4` compartilhado por `k_qw4_block_gemv` e `msl_qw4_block_sub4_dot_direct` |
| `msl_qw4_scar_tb_val_f32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Extrator único de peso `TB[r,k]` (`2-bit` ou `INT4_SCAR`) |
| `msl_qw4_scar_add_term_2e` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Acumulador `2^E` de termo de cicatriz (`2-bit`/`INT4_SCAR`) |
| `msl_qw4_col_spike_accum_xm_2e` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Acumulador `2^E` `COL_SPIKE_FP16` sobre `(xm, xe)` pré-carregado (`msl_qw4_col_spike_term_2e` + `sub = 0..rps-1` em `k_qw4_block_gemv`) |
| `msl_qw4_col_spikes_accum_row_2e` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Loop `2^E` unificado `COL_SPIKE_FP16` |
| `msl_qw4_seal_hier_block` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Selador cooperativo exato `2^E` de bounding-ball `MasterCtrlRing` (Lei 3/7, compartilhado por `3b` single-token e `3b` chunk-end em `k_qw4_scache_mh_update`) |
| `msl_qw4_e8_unpack_octad_f32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Desempacotador sobrecarregado de octeto `Gosset E8` para `float[8]` (`Qw4LatLutSmem*` SRAM e `device const float4*` vetorizado) |
| `msl_qw4_twisted_decode_octad_f32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Template único decodificador de octeto `Twisted-E8` (`Dual`/`Race4`/`Triple`/`JointRace4`) compartilhado por `embed_lookup`, `block_gemm`, `block_sub4_dot_direct` e `i4_sgm` |
| `msl_qw4_e8h_sram_octad_f32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Decodificador branchless algébrico SRAM `Construction-A E8H` (`7/8/9`) via `Qw4LatLutSmem.e8h_u16` (`4×` menos BW SRAM, fail-closed `0xFFFFu`) |
| `msl_qw4_e8h_octad_dot_f32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Produto interno SRAM `0.5f`-escalado `Construction-A E8H` (`7/8/9`, `msl_qw4_block_sub4_dot` e `msl_qw4_block_sub4_dot_twisted_gemv`) |
| `msl_qw4_twisted_load_sub4_codes` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Carregador de códigos `p1`/`p2`/`p3`/`rot16` `Twisted-E8` (`3..6`) com fast-skip compartilhado por `block_gemv`, `block_gemm`, `block_sub4_dot_direct` e `i4_sgm` |
| `msl_qw4_block_sub4_dot_twisted_gemv` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Dot `Twisted-E8` (`3..6`) e `HOLO4_E8H_14B` (`8`) 16-colunas por dualidade ortogonal sobre planos não-escalados `Q_pl^T x` em `k_qw4_block_gemv` |
| `msl_qw4_block_sub4_dot_direct` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | MSL | Dot unificado direto 16-colunas para todos os codecs `0..9` (zero planos `x_rot` extras), compartilhado por `k_qw4_block_gemm` slow e `k_qw4_block_gemm_i4_sgm` Step C |
| `msl_qw4_ld_u16` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | `MSL` | Leitor MSL desalinhamento-seguro de `uint16_t` LE (`Lei 8`) |
| `ScarJsonCursor` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Cursor do micro-lexer RFC-8259 |
| `scar_json_skip_ws` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Avanço de espaços RFC-8259 sobre `ScarJsonCursor` |
| `scar_json_parse_string` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Parser de string JSON com decodificação UTF-8/surrogates e modo NUL-safe (`allow_nul`) |
| `scar_json_parse_u64` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Parser overflow-safe de inteiro JSON `uint64_t` |
| `scar_json_parse_f64` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Parser finito RFC-8259 `double` sobre `ScarJsonCursor` |
| `scar_json_parse_bool` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Parser de booleano JSON (`true`/`false`) |
| `scar_json_parse_null` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Parser de literal JSON `null` sobre `ScarJsonCursor` |
| `scar_json_skip_value` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Skipper recursivo com limite de profundidade `<= 32` sobre `ScarJsonCursor` |
| `scar_json_escape_bytes` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Escapador RFC-8259 de bytes UTF-8 para interior de string JSON |
| `ScarQw4StateLayerBind` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Adapter interno de ponteiros por camada |
| `ScarQw4StateEngineBind` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Adapter interno de estado global compartilhado por C99 (`dn_state_transposed=1`) e Metal (`0`) |
| `scar_qw4_state_calc_total_bytes` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Calculadora 64B-alinhada overflow-safe do tamanho exato de snapshot `SCARQW4S` |
| `scar_qw4_state_pack_mem` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Serializador único `SCARQW4S` com transposição `[nv,vd,kd]->[nv,kd,vd]` e auto-validação |
| `scar_qw4_state_unpack_mem` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Desserializador único transacional 2-fases fail-closed `SCARQW4S` |
| `scar_qw4_state_save_file_bind` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Escritor atômico (`scar_write_buffer_atomic`, zero `O_TRUNC`) de arquivo `.qw4state` |
| `scar_qw4_state_load_file_bind` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Leitor `O_NOFOLLOW` + `S_ISREG` + `read()` exato (zero `SIGBUS`) de arquivo `.qw4state` |
| `scar_qw4_state_compute_geom_hash` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Fingerprint FNV1a-64 de pesos + geometria + dinâmica + `uscar_fingerprint` |
| `scar_qw4_biorth_recompute_ginv_head_f64` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Solver Cholesky FP64 por cabeça `(G + lam I)^{-1}` + `u_loo` com guarda de envelope SPD Woodbury |
| `scar_json_parse_i64` | `native/include/ai/poc/scar_qw4_internal.h` | `C11/C++20` | Parser overflow-safe JSON `int64_t` em `scar_safetensors.c` |
| `SCAR_QW4_MIN_RING_LEN` | `native/include/ai/poc/scar_qw4_math.inc` | All | Piso canônico `4u` da capacidade do `SlidingRing` SCache Qw4 |
| `SCAR_QW4_MAX_RING_LEN` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto canônico `2048u` da capacidade do `SlidingRing` SCache Qw4 |
| `SCAR_QW4_MAX_BIORTH_SLOTS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto canônico `256u` da roda dupla biortogonal SCache Qw4 |
| `SCAR_QW4_MAX_HEAD_DIM` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto canônico `1024u` de `head_dim` QSA/SCache GQA |
| `scar_qw4_validate_routed_expert_proj_dims` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Validador único independente de ordem `[2*moe_inter, D]` / `[D, moe_inter]` de especialistas roteados |
| `scar_qw4_validate_shared_expert_proj_dims` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Validador único independente de ordem `[sh_inter, D]` / `[D, sh_inter]` |
| `scar_qw4_validate_shared_expert_blob` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Validador Law-1 independente de ordem dos 3 blobs `shared_expert` (`scar_rank <= 64`, `nt > 0`, `*io_sh_inter`) |
| `scar_qw4_validate_ple_layer_geom` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Validador Law-1 único da subcamada PLE/Engram (`key/val/conv1d/norms` vs `ScarEngramHeaderV1`) |
| `scar_test_qw4_reseal_state_crcs` | `native/tests/poc/scar_qw4_test_fixture.h` | C/C++ | Helper único de resselagem dual CRC32 `SCARQW4S` para suítes adversariais C99/Metal |
| `ScarQw4ScacheLayerSizes` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Tamanhos overflow-safe de buffers O(1) `SCache MH` |
| `scar_qw4_calc_scache_layer_sizes` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Calculador único de buffers O(1) `SCache MH` |
| `scar_qw4_state_bind_init_common` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Inicializador único de `ScarQw4StateEngineBind` |
| `scar_qw4_write_bank_specs_to_meta` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Escritor único do espelho `bank_spec[0..nb-1]` em `d_sc_meta` |
| `scar_qw4_scache_clear_banks_host` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Limpeza seletiva O(1) host/UMA de `ScarRingBank` |
| `scar_qw4_should_dispatch_biorth` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Guarda única de despacho `6b` cobrindo `PROMOTE` e transbordo `FREEZE_ONCE -> Bank 0` |
| `scar_qw4_scache_reverse_range_host` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Reversor in-place zero-scratch de faixa de slots `ScarRingBank` |
| `scar_qw4_scache_compact_remove_tag_host` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Compactação cronológica zero-scratch 3-reversões por `ring_tag` |
| `scar_qw4_init_gpu_sample_params` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Construtor único de `ScarGpuQw4SampleParams` (incl. `auto_cap_gain` + detecção reativa de ciclo) |
| `scar_qw4_hier_invalidate_bank_host` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Invalidador O(1) de bolas `MasterCtrlRing` sobrepostas a um banco em `bank_clear_mask`/`bank_set_tag` |
| `scar_qw4_hier_seal_block_host` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Selador exato FP64 de bloco 32-slots `MasterCtrlRing` com guarda `ring_fp16` |
| `scar_qw4_hier_rebuild_all_host` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Reconstrutor lazy pós-`load_state` zerando resíduos `EPHEMERAL` e selando blocos cheios |
| `scar_qw4_calc_drain_ring_sizes` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Calculadora overflow-safe única de tamanho do anel drain `Biorth -> .uscar v2` |
| `scar_qw4_calc_work_sc_bytes` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Calculadora overflow-safe única de `d_work_sc` (incl. `s_attn_stash` + `surp_stash` + `d_L_h` + `chunk_stash`) |
| `scar_qw4_populate_gpu_step_metrics` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Preenchedor único de `ScarQw4StepMetrics` a partir dos buffers de telemetria GPU |
| `scar_qw4_extract_bank_rvals` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Extração canônica de `brvals[SCAR_QW4_MAX_RING_BANKS]` para `scar_qw4_hier_rebuild_all_host` |
| `scar_qw4_uscar_refresh_hdr` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Atualização CRC32-verificada de `UScarHeaderV2` em `MAP_SHARED` |
| `scar_qw4_uscar_plan_capture` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Planejador único de captura Online RRR `(r_use, max_obs, stride)` |
| `scar_qw4_uscar_mint_from_cap_rows` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Unpack + causal targets + `uscar_v2_mint_rrr_cartridge` + refresh + `scar_secure_zero_mem` |
| `scar_qw4_unit_row_2e_knorm_f32` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Normalização unitária `2^E` host retornando `knorm_u32` empacotado 32-bit sem clamp `FLT_MAX` |
| `scar_qw4_biorth_rebuild_ginv_all_host` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Reconstrutor único FP64 Cholesky de `sc_biorth_ginv` + `u_loo` pós-`load_state` |
| `scar_qw4_raw_f16_matvec` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Matvec FP16 bruto com acumulação FP64 |
| `scar_qw4_moe_route_topk_tsallis15_f32` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Roteador MoE Top-K + `Tsallis-1.5` (`scar_qw4_engine_cpu.c` + sondas QMC `scar_qw4_convert.c`) |
| `scar_qw4_init_model_info_base` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Inicializador base único de `ScarQw4ModelInfo` em `scar_qw4_{cpu,metal,cuda}_open` |
| `scar_qw4_validate_collect_calib_args` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Validador fail-closed de `collect_calib_stats` |
| `scar_qw4_calib_sq_to_rms_f32` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Conversor fail-closed `sqrt(sq_sum * inv_n)` -> `float >= 0` |
| `scar_qw4_calib_mass_to_f32` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Conversor fail-closed `mass_d` -> `float >= 0` |
| `scar_qw4_finalize_calib_2e_host` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Finalizador alignment-safe `2^E` `(m, e) -> (gu_col_rms, exp_mass)` |
| `scar_qw4_calc_full_zc_rwss_thresh_bytes` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Limiar overflow-safe `87.5%` RWSS (`(rwss/8)*7`) compartilhado por auto Full-ZC e `scar_qw4_calc_moe_lru_auto_cap_bytes` |
| `scar_qw4_calc_os_headroom_bytes` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Reserva conservadora de OS/scratch `min(512 MiB, rwss/16)` compartilhada por `scar_qw4_calc_moe_lru_auto_cap_bytes` e `scar_qw4_metal.mm` |
| `scar_qw4_calc_moe_lru_auto_cap_bytes` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Calculadora única de folga GPU (`70%` RWSS sob `F_NOCACHE`, `55%` fallback, `87.5%` Full-ZC) |
| `scar_qw4_calc_s3fifo_caps` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Dimensionador único de filas `S3-FIFO-MoE` (`10%` `< 256` slots, `20%` `>= 256` slots, `2x` Ghost) |
| `scar_qw4_align_4k_dma_slot_stride` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Alinhador overflow-safe a `4 KiB` + folga de `4 KiB` para DMA direto `F_NOCACHE` (`>= 64 KiB`) |
| `scar_qw4_init_gpu_scache_params` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Inicializador único de `ScarGpuQw4ScacheParams` compartilhado por Metal (`chunk` + `step`) e CUDA (`has_tag`, `write_tag` mascarado por `SUPERSEDE`, `hier_block_sz`) |
| `ScarQw4SlabAliasPlan` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Plano determinístico de aliasing temporal dos 2 slabs ping-pong de prefill na cauda dos pools `S3-FIFO` |
| `scar_qw4_plan_slab_alias` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Planejador C99 puro (overflow-safe, sem cruzamento de `MTLBuffer`, pulando caudas parciais) de aliasing `LayerMoESlab <-> S3-FIFO` |
| `scar_qw4_validate_hc_layer_geom` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Validador único fail-closed de geometria HC4 8-tensores e `hc_count` uniforme (C99, Metal, CUDA) |
| `scar_qw4_validate_dn_layer_geom` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Validador único fail-closed de presença 9-tensores DeltaNet, exclusão mútua QSA e geometria (C99, Metal, CUDA) |
| `scar_qw4_validate_moe_layer_geom` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Validador único fail-closed de consistência cruzada MoE gate/slab/shared (C99, Metal, CUDA) |
| `scar_test_qw4_fill_harmonic` | `native/tests/poc/scar_qw4_test_fixture.h` | C/C++ | Gerador harmônico determinístico Zero-Gaussiana de fixtures Qwen4-SCache |
| `scar_test_qw4_encode_mat` | `native/tests/poc/scar_qw4_test_fixture.h` | C/C++ | Codificador de matriz `SC2DSCAR v2` estendido de teste |
| `scar_test_qw4_build_full_fixture` | `native/tests/poc/scar_qw4_test_fixture.h` | C/C++ | Construtor de bundle sintético completo Qwen4-SCache (DeltaNet+SCache+MoE+HC4+PLE+BPE+`.uscar v2`) |
| `scar_test_qw4_build_full_fixture_ex` | `native/tests/poc/scar_qw4_test_fixture.h` | C/C++ | Construtor parametrizado (`FINAL_NORM` ou `FINAL_HC` raiz `lowrank=5*D` sem `FINAL_NORM`) |
| `SCAR_TEST_QW4_FIX_FINAL_HC` | `native/tests/poc/scar_qw4_test_fixture.h` | C/C++ | Bitmask flag `1` de fixture Qwen4-SCache: emite `FINAL_HC` raiz (`lowrank=5*D`) sem `FINAL_NORM` |
| `SCAR_TEST_QW4_FIX_RAW_F16_T2` | `native/tests/poc/scar_qw4_test_fixture.h` | C/C++ | Bitmask flag `2` de fixture Qwen4-SCache: promove projeções da allowlist Tier-2 para `RAW_FP16` |
| `SCAR_TEST_QW4_FIX_BAD_RAW_F16_QKV` | `native/tests/poc/scar_qw4_test_fixture.h` | C/C++ | Bitmask flag `4` adversarial: força `RAW_FP16` em `DN_IN_QKV` fora da allowlist (deve ser rejeitado fail-closed) |
| `SCAR_TEST_QW4_FIX_BAD_NAN_F16` | `native/tests/poc/scar_qw4_test_fixture.h` | C/C++ | Bitmask flag `8` adversarial: injeta `0x7E00` (`qNaN`) em `DN_IN_A` `RAW_FP16` (deve ser rejeitado fail-closed) |
| `SCAR_TEST_QW4_FIX_APEX_HEADS_F16` | `native/tests/poc/scar_qw4_test_fixture.h` | C/C++ | Bitmask flag `64`: emite `EMBED_TOKENS` e `LM_HEAD` separados em `RAW_FP16` |
| `SCAR_TEST_QW4_FIX_APEX_TIED_HEAD` | `native/tests/poc/scar_qw4_test_fixture.h` | C/C++ | Bitmask flag `128`: emite `EMBED_TOKENS` amarrado em `RAW_FP16` sem `LM_HEAD` separado |
| `SCAR_TEST_QW4_FIX_TWISTED_E8_MOE` | `native/tests/poc/scar_qw4_test_fixture.h` | C/C++ | Bitmask flag `256`: codifica projeções densas e experts MoE nos modos `Twisted-E8` (`Dual`/`Race4`/`Triple`) |
| `SCAR_TEST_QW4_FIX_BAD_NAN_EMBED` | `native/tests/poc/scar_qw4_test_fixture.h` | C/C++ | Bitmask flag `512` adversarial: injeta `0x7E00` (`qNaN`) em `EMBED_TOKENS` `RAW_FP16` (rejeição fail-closed) |
| `SCAR_TEST_QW4_FIX_HC_INT4` | `native/tests/poc/scar_qw4_test_fixture.h` | C/C++ | Bitmask flag `1024`: codifica as 6 matrizes HC `{DOWN,UP}` (`FINAL_HC` + `ATTN`/`MLP`) como `INT4_BLK64` `SC2D_BLOB` |
| `SCAR_TEST_QW4_FIX_WAVE_U2B_CODECS` | `native/tests/poc/scar_qw4_test_fixture.h` | C/C++ | Bitmask flag `2048`: codifica `embed`/`dense`/`MoE` nos modos Wave U2B (`JOINT_RACE4_E8`, `E8H_12B`, `HOLO4_E8H_14B`) |
| `scar_test_qw4_build_full_fixture_custom` | `native/tests/poc/scar_qw4_test_fixture.h` | C/C++ | Construtor parametrizado (`SCAR_TEST_QW4_FIX_*` bitmask, `moe_inter`, `top_k`, `include_moe`) de fixtures Qwen4 |
| `SCAR_TEST_QW4_FIX_SPLIT_MOE_BLOB` | `native/tests/poc/scar_qw4_test_fixture.h` | `C11/C++20` | Bitmask `16`: empacota `MOESLAB1` não-contíguo `gate_up` antes de `down` para exercitar Split-Blob `pread` |
| `SCAR_TEST_QW4_FIX_NO_HC_NO_NORM` | `native/tests/poc/scar_qw4_test_fixture.h` | `C11/C++20` | Bitmask `32`: omite `HC` + `INPUT_NORM` + `POST_ATTN_NORM` para exercitar `norm_in == d_batch_h_state @ norm_in_off > 0` |

### Estado 2 — Uso Único em Header/Shader Compartilhado (`<= 1` consumidor ativo)

| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `SCAR_QW4_RMS_AUX0_HAS_W_BIT` | `native/include/ai/poc/scar_qw4_math.inc` | Bit `0x01u` `has_w` em `ep.aux0` |
| `SCAR_QW4_RMS_AUX0_SKIP_RMS_BIT` | `native/include/ai/poc/scar_qw4_math.inc` | Bit `0x02u` `skip_rms` em `ep.aux0` |
| `SCAR_QW4_RMS_AUX0_Z_GATE_BIT` | `native/include/ai/poc/scar_qw4_math.inc` | Bit `0x04u` `apply_z_gate` em `ep.aux0` |
| `SCAR_QW4_RMS_AUX0_STRIDE_SHIFT` | `native/include/ai/poc/scar_qw4_math.inc` | Shift `3u` de `row_stride` em `ep.aux0` |
| `msl_tg_reduce_sum_uint` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | Redução cooperativa soma `uint` Law-3 uniforme para busca binária paralela `elastic_evict` em `k_qw4_scache_mh_update` |
| `msl_qw4_biorth_woodbury_update` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | Atualização incremental slim Schur–Woodbury $\mathcal{O}(M^2)$ de $G^{-1}$ e `u_loo`, zero polos duais, `1×` em `k_qw4_scache_mh_biorth_update` |
| `msl_qw4_f16x4_is_fast_normal` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | Predicado `ushort4` FP16 fast-normal, `1×` em `msl_qw4_simd32_dot_2e_tg_dev_f16` |
| `msl_qw4_int4_unpack16_u2` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | Desempacotador `INT4_BLK64` 16-nibbles via `uint2` + `extract_bits` para reuso multi-token, `1×` em `k_qw4_block_gemm` |
| `msl_qw4_int4_dot16_u2` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | Produto escalar `INT4_BLK64` 16-elementos *word-streamed* `4-GPR` `0.0-ULP` (associação esq->dir idêntica), `1×` em `msl_qw4_block_sub4_dot` |
| `msl_qw4_d4_quad_dot_f32` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | Produto interno `0.0-ULP` de quadra `D4 VQ4` via `msl_qw4_d4_unpack_quad_f32x4`, `1×` em `msl_qw4_block_sub4_dot` |
| `msl_top8_margin_tg_top8` | `native/src/ai/poc/metal/scar_qw4_shaders.metal` | Fusão SRAM Top-8 por TG da Stage 1 (`<= 512` valores, `0` varredura DRAM), `1×` em `k_qw4_tsallis15_stage3` |
| `scar_qw4_scache_swap_slot_host` | `native/include/ai/poc/scar_qw4_internal.h` | Swap in-place FP32/FP16 + aux de dois slots `ScarRingBank`, `1×` em `scar_qw4_scache_reverse_range_host` |
| `scar_qw4_state_v2_flags_from_cfg` | `native/include/ai/poc/scar_qw4_internal.h` | Derivador `1×` em `scar_qw4_state_bind_init_common` |

### Estado 3 — Dívida DRY Aberta

- **0 itens.**
