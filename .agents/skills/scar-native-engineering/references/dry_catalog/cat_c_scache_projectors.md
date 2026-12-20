# Categoria C — `SCache` $\mathcal{O}(1)$, `Chunkwise WY`, `Biorthogonal`, Projetores & `Ghost-Jump`

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `C`** · **`136` Estado 1 + `48` Estado 2 = `184` símbolos (`0` Estado 3)**

## Categoria C — `SCache` $\mathcal{O}(1)$, `Chunkwise WY`, `Biorthogonal`, Projetores & `Ghost-Jump`

### Estado 1 — Canônico Compartilhado (Reuso Obrigatório, Zero Bypass)
| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `SCAR_WY_DECAY_SLOPE_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Inclinação `0.02f` da retenção `Chunkwise WY` |
| `SCAR_WY_GAMMA_MIN_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso `0.5f` de retenção `Chunkwise WY` |
| `SCAR_WY_GAMMA_MAX_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto contrativo `1.0f` de retenção `Chunkwise WY` (Wave 5: garante estabilidade espectral $\|\gamma_g\|\le 1$) |
| `SCAR_WY_BETA_SPAN_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Amplitude `0.85f` de escrita `beta` do `Chunkwise WY` |
| `SCAR_KEY_1HOP_CUR_W_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Peso `0.72f` da chave atual no binding 1-hop causal |
| `SCAR_KEY_1HOP_PREV_W_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Peso `0.28f` da chave anterior rotacionada no binding 1-hop |
| `SCAR_KEY_1HOP_ROLL_SHIFT` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Deslocamento `7u` da chave anterior no binding 1-hop |
| `SCAR_RING_KAPPA_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Horizonte `0.035f` do anel deslizante de calota esférica |
| `SCAR_RING_WSUM_EPS_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso `1e-6f` de soma de pesos do `SlidingRing` |
| `SCAR_BIORTH_HASH_BITS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Bits `8u` de hash por bucket da roda dupla biortogonal |
| `SCAR_BIORTH_HASH_STRIDE` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Passo `8u` de projeção hash da roda dupla biortogonal |
| `SCAR_BIORTH_LAMBDA_DEFAULT_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Regularização padrão `1e-3f` da roda biortogonal em FP32/MSL |
| `SCAR_BIORTH_LAMBDA_MIN_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso `1e-6f` de regularização `biorth_lambda` |
| `SCAR_BIORTH_SELF_GAIN_MIN_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso `1e-6f` de ganho próprio da roda biortogonal |
| `SCAR_BIORTH_INACTIVE_EXP` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Sentinela `-1000000000` de expoente de slot biortogonal inativo |
| `SCAR_BIORTH_ACTIVE_EXP_FLOOR` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso `-100000000` de expoente de slot biortogonal ativo |
| `SCAR_BIORTH_UNIT_EXP_BAND` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Banda `2` de expoente unitário para fast-path biortogonal |
| `SCAR_BIORTH_EXP_CLAMP` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Clamp `150` de diferença de expoente biortogonal |
| `SCAR_BIORTH_KAPPA_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Horizonte `0.025f` do portão da roda dupla biortogonal |
| `SCAR_BIORTH_HGATE_GAIN_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Ganho `2.0f` do portão da roda dupla biortogonal |
| `SCAR_BIORTH_DUAL_CLAMP_MAX_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `1.5f` de coeficiente dual biortogonal |
| `SCAR_BIORTH_SAL_DECAY_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Fator de decaimento `0.995f` de saliência por visita de bucket na roda dupla biortogonal (anti-congelamento) |
| `SCAR_CTRL_PROMPT_START_U8` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Byte de controle `0x02u` de início de prompt (`Tri-Compass`) |
| `SCAR_CTRL_PROMPT_END_U8` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Byte de controle `0x03u` de fim de prompt (`Tri-Compass`) |
| `SCAR_CTRL_DOC_END_U8` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Byte de controle `0x04u` (`EOT`) de fronteira de documento em `.scarshard` (reset de lane `SCache` em `scar_corpus_ppmi.c`) |
| `SCAR_USCAR_TOP_M_MAX` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `2u` de buckets roteados por consulta `.uscar v2` |
| `SCAR_GOLDEN_SLICE_ROWS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Posto `8u` do subespaço `GoldenSlice` `U_lang` |
| `SCAR_GOLDEN_GRAD_CLAMP_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Clamp `10.0f` de gradiente de `GoldenSlice` |
| `SCAR_BEHRENS_RANK` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Posto `8u` do projetor oblíquo `Behrens–Scharf` |
| `SCAR_BEHRENS_TOTAL_ROWS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Total `16u` linhas (`[U_tilde_J ; U_J]`) de `BEHRENS_SCHARF` |
| `SCAR_BEHRENS_GRAD_CLAMP_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Clamp `10.0f` de gradiente de `Behrens–Scharf` |
| `SCAR_TRICOMPASS_BUS_MIX_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Peso `0.20f` de injeção do `Tri-Compass` no `SCache` |
| `SCAR_PROPER_TIME_BLOCK_DIM` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Dimensão `64u` de bloco planar `SO(2)` do tempo próprio |
| `SCAR_PROPER_TIME_CLAMP_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Clamp `1.0e6f` do acumulador de tempo próprio |
| `SCAR_GHOST_MAX_BRANCHES` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `64u` de ramos especulativos no `Ghost-Jump` |
| `SCAR_GHOST_MAX_HORIZON` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `32u` passos de horizonte no `Ghost-Jump` |
| `SCAR_GHOST_MAX_VIRT_DELTAS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `34u` deltas virtuais em `VirtualGhostJumpDelta` |
| `SCAR_GHOST_PREFIX_HIST_MAX` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Janela `16u` de histórico de prefixo no `Ghost-Jump` |
| `SCAR_GHOST_FLOW_RANK_CAP` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `8u` de posto de fluxo no `Ghost-Jump` |
| `SCAR_GHOST_PENALTY_MAX_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `1.0e6f` da penalidade anti-loop do `Ghost-Jump` |
| `SCAR_GHOST_HPREV_N2_MIN_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso `1e-8f` de norma quadrática de `h_prev` no anti-loop |
| `SCAR_GHOST_VIRT_SURPRISE_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Surpresa virtual `0.50f` do lookahead `Ghost-Jump` |
| `SCAR_GHOST_LOOP_KAPPA_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Horizonte `0.78f` anti-loop cosseno de estado no `Ghost-Jump` |
| `SCAR_GHOST_NGRAM_LONG_LEN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Comprimento `6u` de ciclo de frase anti-loop no `Ghost-Jump` |
| `SCAR_GHOST_NGRAM_SHORT_LEN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Comprimento `4u` de ciclo curto anti-loop no `Ghost-Jump` |
| `SCAR_GHOST_NGRAM_SHORT_WIN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Janela `16u` para ciclo curto de 4 bytes no `Ghost-Jump` |
| `SCAR_GHOST_VAL_POLE_W_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Peso `0.25f` de alinhamento com `VALUE_POLE` no `Ghost-Jump` |
| `scar_core_wy_decay_slope_g_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Inclinação geométrica multi-escala `0.02 * 4^(-min(g,4))` por subespaço `WY` |
| `scar_core_wy_gamma_g_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Retenção multi-escala contrativa $\text{clamp}(1.0 - s_g\,\beta,\, 0.5,\, 1.0)$ do `Chunkwise WY` |
| `scar_core_wy_gamma_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Retenção `g=0, G=1` do `Chunkwise WY` (wrapper sobre `scar_core_wy_gamma_g_f32`) |
| `scar_core_rrr_energy_denom_ex_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Denominador de energia `RRR` invariante em dimensão (legado) e invariante em `H` (`MH`) |
| `scar_core_rrr_energy_denom_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Wrapper legado (`is_mh=0`) de `scar_core_rrr_energy_denom_ex_f32` |
| `scar_core_ghost_penalized_score_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Avaliador único de logit penalizado anti-loop `Ghost-Jump` sanitizado (C99 + CUDA + Metal MSL) |
| `scar_core_wy_beta_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Taxa de escrita $\beta$ modulada por surpresa |
| `scar_core_wy_bus_channel` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Mapeamento canônico `(g, s) -> canal` no barramento `d_bus` |
| `scar_core_biorth_hgate_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Portão de horizonte da roda dupla biortogonal |
| `scar_core_biorth_clamp_dual_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Clamp seguro de coeficiente dual biortogonal |
| `scar_core_biorth_decay_salience_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Decaimento sanitizado FTZ-imune (`0.995f`, flush `< 1e-30f -> 0.0f`) de saliência na roda dupla biortogonal (`C99` + `Metal MSL` + `CUDA`) |
| `scar_core_clamp_proper_time_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Clamp de tempo próprio planar `SO(2)` |
| `scar_core_proper_time_inv_freq_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Frequência inversa planar `SO(2)` por bloco |
| `scar_core_ghost_clamp_penalty_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Clamp de penalidade anti-loop do `Ghost-Jump` |
| `scar_core_ghost_temp_denom_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Denominador seguro de temperatura no `Ghost-Jump` |
| `scar_core_ghost_trans_conf_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Confiança de transição do lookahead `VirtualGhostJumpDelta` |
| `SCAR_OBLIQUE_PROJ_MAX_RANK` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Posto máximo `256u` do projetor oblíquo `Behrens–Scharf` |
| `SCAR_BEHRENS_UTILDE_NORM_MAX_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Teto `0.45` de norma de `U_tilde_J` no `Behrens–Scharf` |
| `SCAR_BEHRENS_CALIB_PIVOT_MIN_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Pivô mínimo `1e-4` de calibração `Behrens–Scharf` |
| `SCAR_BEHRENS_CALIB_INV_MAX_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Limite `100.0` de inversa na calibração `Behrens–Scharf` |
| `SCAR_BEHRENS_CALIB_ROW_NORM_MAX_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Teto de norma de linha na auto-verificação `Behrens–Scharf` |
| `SCAR_BEHRENS_CALIB_BIORTH_TOL_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Tolerância de biortogonalidade `\|U_tilde_J U_J^T - I_8\|` |
| `SCAR_BEHRENS_OBLIQUE_LR_SCALE_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Escala de passo oblíquo de `Behrens–Scharf` |
| `SCAR_GOLDEN_STIEFEL_LR_SCALE_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Escala de passo Stiefel de `GoldenSlice` |
| `SCAR_GOLDEN_CALIB_PHASE_F32` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Fase harmônica de calibração `GoldenSlice` |
| `SCAR_V1_NULLSPACE_TRACE_EPS_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Piso de traço de covariância `Block-64` no subespaço nulo `V1` |
| `SCAR_BIORTH_LAMBDA_DEFAULT_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Regularização padrão `1e-3` FP64 da roda dupla biortogonal |
| `SCAR_BIORTH_CHOL_DIAG_SQ_MIN_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Piso de diagonal quadrática Cholesky biortogonal em FP64 |
| `SCAR_BIORTH_CHOL_DIAG_MIN_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Piso de diagonal Cholesky biortogonal em FP64 |
| `scar_wy_bus_channel` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Mapeamento canônico `(g, s) -> canal` no barramento `d_bus` |
| `scar_proper_time_inv_freq` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Frequência inversa planar `SO(2)` por bloco em C/C++/CUDA |
| `SCAR_GHOST_ARENA_MAGIC` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Magic canônico `0x53434152474A4D50ULL` (`"SCARGJMP"`) de `ScarGhostArenaHeader` |
| `scar_bus_state_compute_layout` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Layout único $\mathcal{O}(1)$ da arena `ScarBusStateO1` (CPU/Metal/CUDA) |
| `scar_bus_state_bind_arena` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Ligação determinística dos ponteiros de `ScarBusStateO1` |
| `scar_bus_state_validate` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Validador fail-closed de alinhamento/bounds/disjunção/device de `ScarBusStateO1` |
| `scar_ghost_arena_verify_header` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Validador Lei 1 de 10 spans disjuntos de `ScarGhostArenaHeader` |
| `scar_goldenslice_project_f32` | `native/include/scar_operator_core.h` | C11 / C++20 / ObjC++ | Projeção `GoldenSlice` `I - U_lang^T U_lang` FP64-sanitizada (+ normalização `2^E` opcional; `13×` em C99/Metal/tests) |
| `scar_proper_time_so2_rotate_block64_f32` | `native/include/scar_operator_core.h` | C11 / C++20 | Rotação planar `SO(2)` Block-64 de tempo próprio FP64-sanitizada (`+t` fwd / `-t` bwd; `8×` em CPU/Lean/tests) |
| `scar_tricompass_build_f32` | `native/include/scar_operator_core.h` | C11 / C++20 | Construtor único C99 de entrada `Tri-Compass` + update `h_prev` (`5×` em CPU/tests) |
| `scar_biorth_refresh_duals_2e_f32` | `native/include/scar_codec_internal.h` | C11 / C++20 | Atualizador único `2^E` de polos duais biortogonais (FP64 Cholesky) |
| `scar_oblique_proj_validate_apply_args` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Validador único fail-closed de argumentos de projeção oblíqua |
| `scar_dev_behrens_scharf_clean128_inplace` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Limpeza oblíqua `Behrens–Scharf` 128T em `.shared` puro (`4×` em 2 `.cu`) |
| `scar_dev_goldenslice_project128_f32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Template único 128T `GoldenSlice` `I - U_lang^T U_lang` em `.shared` puro (`NormalizeUnit=true/false`, `5×` em `.cuh`/`.cu`) |
| `scar_dev_proper_time_so2_rotate_block64_f32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Rotação planar `SO(2)` Block-64 FP64-sanitizada em device (`3×` em 2 `.cu`) |
| `scar_dev_tricompass_build128_f32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Construtor 128T `Tri-Compass` em device (`2×` em 2 `.cu`) |
| `scar_dev_scache_ring_weights_warp_f32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Pesos warp-per-slot `<Threads, WriteOut>` (`128`/`256`, `0` barreiras/slot) de `SlidingRing` em `.shared` puro (`5×` em `.cuh`/`.cu`) |
| `scar_dev_scache_biorth_weights_warp_f32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Pesos warp-per-slot `<Threads, WriteOut, ApplyHgateToOut>` (`128`/`256`, `0` barreiras/slot) de `BiorthogonalDualWheel` em `.shared` puro (`4×` em `.cuh`/`.cu`) |
| `SCAR_SCACHE_COS_INIT_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Sentinela `-2.0f` estritamente abaixo do cosseno `[-1, 1]` para inicialização determinística `max_cos`/`max_sup` (C99 + CUDA + Metal MSL) |
| `scar_dev_unit_proj_grad_f32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Pullback tangente unitário `((g - dot_gu * u) * inv_n)` FP64->FP32 (`10×` em `Behrens–Scharf`/1-hop/`Tri-Compass`/`h_origin` bwd) |
| `scar_dev_mat8_dot128_f64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Produto interno cooperativo 128T de 8 linhas em `.shared` puro (`2` barreiras vs `16`; `Behrens–Scharf` fwd + `GoldenSlice` fwd/bwd, `4×` em `.cuh`/`.cu`) |
| `scar_dev_mat8_sub_elem_f64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Subtração elemento-a-elemento de projeção rank-8 `base - sum_k coeff8[k] * mat8[k, d]` (`8×` em `.cuh`/`.cu`) |
| `scar_dev_coop128_reduce_sum8_f64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Redução cooperativa simultânea `8`-canais FP64 em `.shared` puro (`2` barreiras vs `16`; `mat8_dot128` + `Behrens–Scharf` bwd + `Tri-Compass` bwd, `5×` em `.cuh`/`.cu`) |
| `scar_dev_find_batch_for_pulse` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Busca binária upper-bound `p -> b` em `d_pulse_offsets` imune a batches vazios/offsets negativos e fail-closed `B` (`5×` em `scache_uscar_rrr.cu`) |
| `SCAR_V1_NULLSPACE_RIDGE_ALPHA_F64` | `native/include/scar_math_2e.h` | C11 / CUDA | Coeficiente escala-invariante `1e-2` do projetor nulo Kalman `V1` (`lambda_eff = alpha * tr(C) / 64`) |
| `scar_block64_nullspace_projector_from_cov_f32` | `native/include/scar_operator_core.h` | C11 (`libscar_codec`, `scar_lean_cpu.c`) | Projetor nulo Kalman Block-64 escala-invariante `2^E`-prescaled Cholesky (`5.6e-41f .. FLT_MAX`) |
| `SCAR_MH_HEAD_DIM` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Dimensão fixa por cabeça `64u` do `SCache` Multi-Head Block-Diagonal (`M5.14b`) |
| `SCAR_MH_STAGE_RES_SCALE_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Escala residual `0.5f` dos estágios internos intercalados `Pure-MH-WY` (`M5.14b`) |
| `scar_core_mh_geometry_valid` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Validador único fail-closed `d_bus == d_key == G * 64` do modo `SCACHE_MH` (`M5.14b`) |
| `scar_core_wy_head_key_dim` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Largura de chave por cabeça (`64u` em MH, `d_key` em legado) compartilhada por C99/Metal/CUDA (`M5.14b`) |
| `scar_core_wy_head_key_off` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset de chave por cabeça (`g * 64u` em MH, `0u` em legado) compartilhado por C99/Metal/CUDA (`M5.14b`) |
| `scar_core_wy_decay_slope_ex_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Seletor único de inclinação `WY` (MH LUT-16 vs legado multi-escala, `M5.14b`) |
| `scar_core_wy_gamma_ex_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Retenção contrativa `WY` unificada MH (`tau in [4..8192]`) vs legado (`M5.14b`) |
| `scar_core_wy_bus_channel_ex` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Mapeamento único `(g, s) -> canal` contíguo (`g*64+s`) em MH vs intercalado em legado (`M5.14b`) |
| `scar_core_ring_should_write_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Predicado unificado de escrita no `SlidingRing` (`M5.14b`, C99/Metal/CUDA) |
| `scar_wy_bus_channel_ex` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Wrapper C/C++/CUDA de `scar_core_wy_bus_channel_ex` (`M5.14b`) |
| `scar_dev_warp_unit64_f32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Normalização unitária `2^E` warp-level 64-dim em registradores (`0` SMEM, `0` ponteiros, Lei 6 pura; `7×` em `scache_uscar_rrr.cu` + `uvv_titan_engine.cu`) |
| `scar_dev_warp_unit64_bwd_f32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Pullback analítico unitário `2^E` warp-level 64-dim em registradores (`0` SMEM, `0` ponteiros, Lei 6 pura; `4×` em `scache_uscar_rrr.cu`) |
| `cuda_bus_concat_hf_hw` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Concatenação `[hf \| hw] -> x_qkv` reutilizável em `scache_uscar_rrr.cu` & `uvv_titan_engine.cu` (`M5.14b`) |
| `cuda_scache_mh_inner_prep_qkv_fwd` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Preparação QKV (unit_2e por cabeça + sat V + beta) dos estágios internos `Pure-MH-WY` (`M5.14b`) |
| `cuda_scache_mh_inner_bus_inject_fwd` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Injeção residual `pbus += 0.5 * sat(wy_l)` dos estágios internos `Pure-MH-WY` (`M5.14b`) |
| `cuda_scache_mh_inner_bus_uninject_and_sat_bwd` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Reversão $\mathcal{O}(1)$ `pbus -= 0.5 * sat(wy_l)` + pullback exato `sat` (`M5.14b`) |
| `cuda_scache_mh_inner_prep_qkv_bwd` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Pullback analítico QKV (unit_2e por cabeça + sat V + beta) dos estágios internos `Pure-MH-WY` (`M5.14b`) |
| `cuda_scache_mh_inner_accum_dx_hf_hw` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Acumulação `dx_qkv -> (g_phf, g_phw)` reutilizando `scar_bus_split_dx_qkv_kernel` (`M5.14b`) |
| `SCAR_WY_CKPT_SLOTS_LEGACY` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Slots $\mathcal{O}(1)$ legado (`12u`) de checkpoints WY para `d_k_head > 64` (`Wave 7A-1a`) |
| `SCAR_WY_CKPT_SLOTS_DEFAULT` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Slots $\mathcal{O}(1)$ padrão (`36u`: 4 reservados + 32 diretos, zero-replay até `T<=2048 @ C=64`) para MH / `d_k_head <= 64` (`Wave 7A-1a`) |
| `SCAR_WY_CKPT_RSV_SLOTS` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Slots reservados (`4u`: `g_dw`, `g_w_cur`, `g_w_c0`, `g_u_ext`) da arena WY (`Wave 7A-1a`) |
| `SCAR_WY_CKPT_SLOTS_MIN` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Mínimo fail-closed (`8u`) de slots para ativar checkpoints WY pré-populados (`Wave 7A-1a`) |
| `scar_wy_clamp_chunk_size` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Clamp canônico `1..64` de `wy_chunk_size` compartilhado host/device `fwd`/`bwd` (`Wave 7A-1a`) |
| `scar_wy_default_ckpt_slots` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Seletor único $\mathcal{O}(1)$ de slots WY (`36u` MH/`d_k_head<=64`, `12u` legado) compartilhado entre `scache_uscar_rrr.cu` & `uvv_titan_engine.cu` (`Wave 7A-1a`) |
| `scar_wy_effective_bwd_chunk_size` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Tamanho efetivo de chunk `min(clamp(C), d_k_head)` alinhando 1:1 `cuda_wy_fwd_scan` e `cuda_wy_bwd_scan` (`Wave 7A-1a`) |
| `scar_wy_ckpt_plan` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Particionador 2-níveis `(seg_len, n_macro, k_local)` único entre `fwd` e `bwd` WY (`Wave 7A-1a`) |
| `scar_wy_use_tiled16` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Predicado único de despacho Dekker-WMMA `tiled16` vs `reg64` (`d_k_head > 64 \|\| (d_k_head >= 16 && C >= 16)`, `Wave 7A-1a`) |
| `scar_rrr_per_batch_work_floats` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Dimensionamento único por batch do workspace paralelo de `Online RRR` (`scache_uscar_rrr.cu` `workspace_floats_ex` + `online_rrr`, `Wave 7A-1a`) |
| `SCAR_RING_BANDED_TILE_Q` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Largura de tile `64u` (`Q`/`K`) do `SlidingRing` 768-CTA Banded `Dekker-WMMA` (`fwd`/`bwd_dq`/`bwd_dkv`/host grid, `Wave 7A-1b`) |
| `SCAR_BIORTH_BUCKET_SMEM_MAX` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Teto `64u` de `slots_per_bkt` para Cholesky+TRSM `inv_Lii` em `.shared` puro (`scache_uscar_rrr.cu` `25×` + `.cuh`, `Wave 7A-1b`) |
| `scar_scache_use_split_rb_fast` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Predicado único de despacho e workspace do caminho Split-RB (`Banded Ring` + `2-Stage Biorth`, `Wave 7A-1b`) |
| `scar_dev_biorth_hash_bucket` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Hash sign-bit canônico de bucket `BiorthogonalDualWheel` (`NaN->0` parity, compartilhado por `fuse_kernel` e `biorth_bucket_fwd`, `Wave 7A-1b`) |
| `scar_dev_biorth_cos_better` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Comparador determinístico de cosseno com desempate menor `s` (`6×` em `biorth_bucket_fwd` e `ring_biorth_bwd`, `Wave 7A-1b`) |
| `scar_dev_biorth_unpack_max_u64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Desempacotador IEEE-754 ordenável `(max_bcos, s_star) -> h_gate` compartilhado por `fuse_parallel`, `fusion_bwd`, `bwd_prep_ghgate` e `bucket_bwd` (`Wave 7A-1b`) |

### Estado 2 — Uso Único (`<= 1` uso direto ou `1` TU local, Alvo de Promoção Definido)
| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `SCAR_BEHRENS_CALIB_GRAM_RIDGE_F64` | `native/include/scar_math_2e.h` | Já em `scar_math_2e.h` (`1×` em `uvv_titan_engine.cu`; promover no 2º calibrador) |
| `scar_wy_subspace_row_from_channel` | `native/include/scar_model_layout.h` | Já em `scar_model_layout.h` (oráculo exclusivo de teste `test_c99_phase0.c`, `0` chamadores de produção) |
| `scar_dev_wy_build_and_invert_L_tile` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (se outro `.cu` precisar de `Chunkwise WY`) |
| `SCAR_WY_FWD_S_TILE_SHIFT` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (constante compile-time `4u` acoplada host/device para `gridDim.z` fwd WY, `1` TU local) |
| `SCAR_WY_FWD_S_TILE_ROWS` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (constante compile-time `16u` acoplada host/device para `gridDim.z` fwd WY, `1` TU local) |
| `SCAR_WY_BWD_S_TILE_SHIFT` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (constante compile-time `6u` acoplada host/device para `gridDim.z` bwd WY, `1` TU local) |
| `SCAR_WY_BWD_S_TILE_ROWS` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (constante compile-time `64u` acoplada host/device para `gridDim.z` bwd WY, `1` TU local) |
| `scar_dev_wy_solve_u_warp` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (se outro `.cu` precisar de `Chunkwise WY`) |
| `scar_dev_wy_load_tile16` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (carregador cooperativo 128T `16`-col em `s_tile[64][17]`, `2×` local em `scache_uscar_rrr.cu`) |
| `scar_dev_wy_wmma_load_va_row2` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (carregador global `va[2]` row-major `16x64x16` WY Dekker-WMMA, `4×` local em `scache_uscar_rrr.cu`) |
| `scar_dev_wy_wmma_load_va_col2` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (carregador global `va[2]` col-major `16x64x16` WY Dekker-WMMA, `2×` local em `scache_uscar_rrr.cu`) |
| `scar_dev_wy_wmma_load_vb_row8` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (carregador global `vb[8]` row-major `16x64x16` WY Dekker-WMMA, `7×` local em `scache_uscar_rrr.cu`) |
| `scar_dev_wy_wmma_load_vb_col8` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (carregador global `vb[8]` col-major `16x64x16` WY Dekker-WMMA, `3×` local em `scache_uscar_rrr.cu`) |
| `scar_dev_wy_handoff_tri_to_acc8` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (handoff `(r_lo, col16) -> (s_loc, c_sub)` via `s_m16` no Phase 3A WY, `2×` local em `scache_uscar_rrr.cu`) |
| `scar_dev_wy_reduce_m16_cols` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (redução cooperativa de colunas `<Negate>` de `s_m16` em `.shared`, `3×` local em `scache_uscar_rrr.cu`) |
| `scar_dev_scache_ring_weights128_f32` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (wrapper fino `128T` sobre `scar_dev_scache_ring_weights_warp_f32<128>`, `1×` em `uvv_titan_engine.cu` Ghost-Jump) |
| `scar_dev_scache_biorth_weights128_f32` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (wrapper fino `128T` sobre `scar_dev_scache_biorth_weights_warp_f32<128>`, `1×` em `uvv_titan_engine.cu` Ghost-Jump) |
| `scar_dev_wy_process_chunk_rows_reg64` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (laço 4-warp `d_key <= 64` `reg64` sobre `[s_beg, s_end)` compartilhado por `fwd`, `advance` e `bwd<2>`, `3×` local em `scache_uscar_rrr.cu`) |
| `scar_dev_wy_process_chunk_rows_tiled16` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (processador `d_key > 64` 16×64×16 Dekker-WMMA WY compartilhado por `fwd` e `advance`, `2×` local em `scache_uscar_rrr.cu`) |
| `scar_dev_wy_advance_chunk_state` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (avanço de estado WY sobre `[s_beg, s_end)` para checkpointing 2-níveis $\sqrt{N}$, `3×` local em `scache_uscar_rrr.cu`) |
| `scar_dev_wy_chunk_bwd_exact_tiled16` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (adjunto reverso WY exato 2-passos por chunk `d_key >= C_max` paralelizado em `gridDim.z` `s`-tiles com `0 B` stack, `1×` local em `scache_uscar_rrr.cu`) |
| `SCAR_SCACHE_RB_BWD_TILE` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (faixa SMEM `512u` do backward tiled warp-parallel unificado Ring/Biorth, local em `scache_uscar_rrr.cu`) |
| `SCAR_BIORTH_DUAL_NORM_SQ_CAP_F64` | `native/src/cuda/scache_uscar_rrr.cu` | `native/include/scar_math_2e.h` (teto `1.0e6` de norma quadrática de polo dual no backward Biorth, local em `scache_uscar_rrr.cu`) |
| `scar_dev_key_1hop_bwd_stats128` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (estatísticas 128T `inv_b`/`f_dk` do estêncil 1-hop `p`/`p+1`, `2×` local em `scache_uscar_rrr.cu`) |
| `scar_bus_prep_behrens_bwd_kernel` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (kernel 128T Behrens–Scharf+unit_2e bwd reutilizado para `q` e `k` in-place, `2×` local em `scache_uscar_rrr.cu`) |
| `scar_sc2_uscar_slot_obs_cos` | `native/src/c99/scar_scientific_scache_proj.c` | `native/include/scar_codec_internal.h` (se recall parcial mascarado `.uscar v2` for usado fora do módulo científico) |
| `scar_lean_wy_advance_chunk_f32` | `native/src/c99/scar_lean_cpu.c` | `native/include/scar_operator_core.h` (avanço de chunk `Chunkwise WY` para checkpointing $\mathcal{O}(1)$ 12-slots, local em `scar_lean_cpu.c`) |
| `SCAR_WY_BETA_BASE_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`0.15f`, `1×` em `scar_core_wy_beta_f32`) |
| `SCAR_BIORTH_CHOL_DIAG_SQ_MIN_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`1e-12f`, `1×` em `scar_infer_shaders.metal`) |
| `SCAR_BIORTH_CHOL_DIAG_MIN_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`1e-6f`, `1×` em `scar_infer_shaders.metal`) |
| `SCAR_BEHRENS_INIT_DAMP_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`1×` em `scar_container.c`) |
| `SCAR_PROPER_TIME_BASE_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`1×` em `scar_core_proper_time_inv_freq_f32`) |
| `SCAR_USCAR_DEFAULT_KAPPA_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`1×` em `scar_uscar_v2.c`) |
| `SCAR_GHOST_TRANS_LOGIT_W_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`1×` em `scar_core_ghost_trans_conf_f32`) |
| `scar_core_ghost_ngram_repeat_score_f32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (penalidade n-grama/run anti-loop `Ghost-Jump`, `1×` em `scar_core_ghost_penalized_score_f32`) |
| `SCAR_PROJ_CALIB_BETA_SCALE_F32` | `native/include/scar_math_2e.h` | Já em `scar_math_2e.h` (`1×` em `uvv_titan_engine.cu`) |
| `scar_core_wy_mh_decay_slope_f32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (LUT periódica 16-entradas log-espaçada $\tau_h \in [4..8192]$, `1×` em `scar_core_wy_decay_slope_ex_f32`) |
| `scar_core_cycle_has_interleaved_mem` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (regra canônica de posicionamento intercalado dos estágios internos `L_mem`, `1×` em `scar_container.c`) |
| `SCAR_RRR_PER_BATCH_META_FLOATS` | `native/src/cuda/scar_cuda_common.cuh` | Já em `scar_cuda_common.cuh` (`8ULL` metadados por batch do `Online RRR` paralelo, `1×` em `scar_rrr_per_batch_work_floats`) |
| `SCAR_BEHRENS_BWD_MAX_CTAS` | `native/src/cuda/scar_cuda_common.cuh` | Já em `scar_cuda_common.cuh` (`256u` teto de CTAs da redução parcial sem atômicos `Behrens–Scharf`, `1×` em `scache_uscar_rrr.cu`) |
| `scar_scache_can_ring_banded` | `native/src/cuda/scar_cuda_common.cuh` | Já em `scar_cuda_common.cuh` (predicado de elegibilidade `Banded Ring` `is_mh && rl<=512`, `1×` em `scar_scache_use_split_rb_fast`) |
| `SCAR_RING_BANDED_MAX_RL` | `native/src/cuda/scar_cuda_common.cuh` | Já em `scar_cuda_common.cuh` (teto `512u` de `ring_len` elegível ao `Banded Ring` `Dekker-WMMA`, `1×` em `scar_scache_can_ring_banded`) |
| `scar_scache_can_biorth_bucket` | `native/src/cuda/scar_cuda_common.cuh` | Já em `scar_cuda_common.cuh` (predicado de elegibilidade `2-Stage Biorth` `bbuckets>=2 && spb<=64`, `1×` em `scar_scache_use_split_rb_fast`) |
| `scar_dev_biorth_pack_max_u64` | `native/src/cuda/scar_cuda_common.cuh` | Já em `scar_cuda_common.cuh` (empacotador `uint64_t` ordenável para `atomicMax` com tie-break determinístico menor `s`, `1×` em `scar_biorth_bucket_fwd_kernel`) |
| `scar_dev_atomic_max_u64` | `native/src/cuda/scar_cuda_common.cuh` | Já em `scar_cuda_common.cuh` (`atomicMax` portátil `uint64_t` via `atomicCAS` para `sm_75..120`, `1×` em `scar_biorth_bucket_fwd_kernel`) |
| `scar_dev_ring_virtual_row` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (mapeador global de linha virtual `v in [0, rl+L_b)` para `init_ring`/batch, `5×` local em `scache_uscar_rrr.cu`) |
| `scar_dev_ring_virtual_key_norm2_warp8` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (redução intra-warp 8-lanes `\|\|K_v\|\|^2` para strip de 16 chaves virtuais, `2×` local em `scache_uscar_rrr.cu`) |
| `scar_dev_biorth_commit_slot_block256` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (decaimento de saliência, seleção/eviction, undo logging e commit 256T por bucket Biorth, `2×` local em `scache_uscar_rrr.cu`) |

### Estado 3 — Dívida DRY Aberta
- **0 itens.**
