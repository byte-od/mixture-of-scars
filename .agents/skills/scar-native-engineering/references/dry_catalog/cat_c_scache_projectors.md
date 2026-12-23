# Categoria C — `SCache` $\mathcal{O}(1)$, `Chunkwise WY`, `Biorthogonal`, Projetores & `Ghost-Jump`

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `C`** · **`153` Estado 1 + `79` Estado 2 = `232` símbolos (`0` Estado 3)**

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
| `SCAR_BIORTH_ACTIVE_EXP_FLOOR` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso `-100000000` de expoente de slot biortogonal ativo |
| `SCAR_BIORTH_UNIT_EXP_BAND` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Banda `2` de expoente unitário para fast-path biortogonal |
| `SCAR_BIORTH_HGATE_GAIN_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Ganho `2.0f` do portão da roda dupla biortogonal |
| `SCAR_BIORTH_DUAL_CLAMP_MAX_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `1.5f` de coeficiente dual biortogonal |
| `SCAR_BIORTH_SAL_DECAY_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Fator de decaimento `0.995f` de saliência por visita de bucket na roda dupla biortogonal (anti-congelamento) |
| `SCAR_CTRL_PROMPT_START_U8` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Byte de controle `0x02u` de início de prompt (`Tri-Compass`) |
| `SCAR_CTRL_PROMPT_END_U8` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Byte de controle `0x03u` de fim de prompt (`Tri-Compass`) |
| `SCAR_CTRL_DOC_END_U8` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Byte de controle `0x04u` (`EOT`) de fronteira de documento em `.scarshard` (reset de lane `SCache` em `scar_corpus_ppmi.c`) |
| `SCAR_USCAR_TOP_M_MAX` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `2u` de buckets roteados por consulta `.uscar v2` |
| `SCAR_GOLDEN_SLICE_ROWS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Posto `8u` do subespaço `GoldenSlice` `U_lang` |
| `SCAR_BEHRENS_RANK` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Posto `8u` do projetor oblíquo `Behrens–Scharf` |
| `SCAR_BEHRENS_TOTAL_ROWS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Total `16u` linhas (`[U_tilde_J ; U_J]`) de `BEHRENS_SCHARF` |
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
| `scar_core_rrr_energy_denom_ex_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Denominador de energia `RRR` invariante em dimensão (legado) e invariante em `H` (`MH`) |
| `scar_core_rrr_energy_denom_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Wrapper legado (`is_mh=0`) de `scar_core_rrr_energy_denom_ex_f32` |
| `scar_core_ghost_penalized_score_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Avaliador único de logit penalizado anti-loop `Ghost-Jump` sanitizado (C99 + CUDA + Metal MSL) |
| `scar_core_wy_beta_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Taxa de escrita $\beta$ modulada por surpresa |
| `scar_core_wy_bus_channel` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Mapeamento canônico `(g, s) -> canal` no barramento `d_bus` |
| `scar_core_biorth_hgate_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Portão de horizonte da roda dupla biortogonal |
| `scar_core_biorth_clamp_dual_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Clamp seguro de coeficiente dual biortogonal |
| `scar_core_decay_salience_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Decaimento sanitizado FTZ-imune de saliência (`decay <= 1.0`, flush `< 1e-30f -> 0.0f`; `C99` + `Metal MSL` + `CUDA` + testes) |
| `scar_core_biorth_decay_salience_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Decaimento sanitizado FTZ-imune (`0.995f`, delega a `scar_core_decay_salience_f32`) de saliência na roda dupla biortogonal (`C99` + `Metal MSL` + `CUDA`) |
| `scar_core_clamp_proper_time_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Clamp de tempo próprio planar `SO(2)` |
| `scar_core_proper_time_inv_freq_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Frequência inversa planar `SO(2)` por bloco (delega a `scar_core_so2_inv_freq_base_f32`) |
| `scar_core_so2_inv_freq_base_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Frequência inversa planar `SO(2)` parametrizada em `base_freq` (`scar_core_proper_time_inv_freq_f32` + `scar_qw4_engine_cpu.c` + `scar_infer_shaders.metal`) |
| `scar_core_so2_angle_u32_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Redução exata Cody-Waite $2\pi$ em FP32 para ângulo `SO(2)` de `uint32_t step` (`0..UINT32_MAX`, C99 + Metal MSL + testes) |
| `scar_core_so2_rotate_pair_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Rotação planar `SO(2)` overflow-safe (`amax > 1e37f`) de par `(x0, x1)` (C99 + Metal MSL + testes) |
| `scar_core_qw4_so2_eff_dim` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Dimensão efetiva par `min(cfg_so2_dim, head_dim) & ~1u` de fase planar `SO(2)` em `SCache MH` (C99 + Metal MSL + testes) |
| `SCAR_QW4_SO2_BASE_FREQ_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Base de frequência `1.0e7f` padrão Qwen4 `SO(2)` (`scar_qw4_engine.h` + `test_metal_phase1.mm`) |
| `SCAR_QW4_SCACHE_RING_BETA_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Escala de curvatura `0.5f` do `SlidingRing` `Tsallis-1.5` (`scar_qw4_engine.h` + `scar_infer_shaders.metal` + `scar_qw4_infer.c`) |
| `SCAR_QW4_SCACHE_RING_BETA_MAX_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto fail-closed `4.0f` de `scache_ring_beta` (`scar_qw4_engine.h` + `scar_qw4_infer.c`) |
| `SCAR_QW4_BIORTH_DEDUP_COS_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limiar `0.985f` de deduplicação não-corruptiva per-head no `BiorthogonalDualWheel` (`scar_qw4_engine_cpu.c` + `scar_infer_shaders.metal`) |
| `SCAR_QW4_MIN_BIORTH_SLOTS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso canônico `4u` de slots da roda dupla biortogonal Qw4 (`scar_qw4_engine.h` + `scar_qw4_infer.c` + testes) |
| `SCAR_QW4_MAX_SINK_LEN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto canônico `8u` de attention sinks fixados na Wave L1 (`scar_qw4_engine.h` + `scar_infer_shaders.metal` + `scar_qw4_infer.c`) |
| `SCAR_QW4_MAX_JOINT_SLOTS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `776u` (`512+8+256`) do simplex conjunto competitivo `Tsallis-1.5` (`scar_qw4_engine_cpu.c` + `scar_infer_shaders.metal`) |
| `SCAR_QW4_BIORTH_SAL_CAP_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `1.50f` de saliência estrutural `Biorth` Wave L1 (`scar_math_2e_core.inc` + `scar_qw4_containers.c` + `test_c99_phase0.c`) |
| `scar_core_qw4_biorth_recall_boost_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Reforço Law-7 fail-closed de saliência em hit de recall `Biorth` (`C99` + `Metal MSL` + `CUDA` + Gate 30, Step 2C) |
| `SCAR_QW4_RING_ATTN_MIN_AGE` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Idade mínima `16u` no `SlidingRing` para acumular atenção `Q15` não-local (`scar_qw4_engine_cpu.c` + `scar_infer_shaders.metal`) |
| `SCAR_QW4_Q15_BASE_SCALE_U32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Escala inteira base `32768u` (`Q15`) para acumulação determinística de atenção |
| `SCAR_QW4_SC_META_HDR_LEN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Cabeçalho fixo `8u` `uint32` do buffer GPU `d_sc_meta` (`scar_math_2e_core.inc` + `scar_infer_shaders.metal`) |
| `SCAR_QW4_SC_META_PER_KV` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Stride `4u` `uint32` por cabeça KV em `d_sc_meta` (`scar_math_2e_core.inc` + `scar_infer_shaders.metal`) |
| `SCAR_QW4_SC_META_INNOV_IDX` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice `3u` de `scache_innovation` em `d_sc_meta` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `scar_core_qw4_q15_unit_u32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Quantum inteiro `Q15` overflow-safe por razão `gqa_rep` (`C99` + `Metal MSL` + testes) |
| `scar_core_qw4_prob_to_q15_u32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Conversor determinístico `NaN`-safe `p -> Q15` (`C99` + `Metal MSL` + testes) |
| `scar_core_qw4_attn_sat_sal_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Saliência racional $C^1$ saturada pela atenção não-local `Q15` em `[0.80, 1.35]` (`C99` + `Metal MSL` + testes) |
| `scar_core_qw4_biorth_base_sal_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Saliência base geométrica combinando `s_attn` e surpresa WY `surp` (`C99` + `Metal MSL` + testes) |
| `scar_core_qw4_biorth_age_factor_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Fator de idade racional $C^1$ não-apodrecente em `(0.90, 1.00]` parametrizado por `sal_decay` (`C99` + `Metal MSL` + testes) |
| `scar_core_qw4_loo_uniqueness_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Unicidade ortogonal exata ridge Behrens–Scharf LOO `1 / sqrt((G+lambda I)^-1_mm)` em `[0, 1]` (`C99` + `Metal MSL` + testes) |
| `scar_core_qw4_wfast_gate_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Portão complementar epistêmico `0.08 * (1 - p_max)` de `W_fast` (`C99` + `Metal MSL` + testes) |
| `scar_core_qw4_biorth_ridge_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Ridge adaptativo de Gram Cholesky (`5e-3f` quando `bcnt > hd`, else `1e-3f`; `C99` + `Metal MSL` + testes) |
| `scar_core_qw4_sc_meta_len` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Tamanho `8 + 4 * n_kv` do buffer `d_sc_meta` (`scar_qw4_metal.mm` + testes) |
| `SCAR_QW4_SC_META_BIORTH_EVICT_IDX` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice de cabeçalho `5u` de `d_sc_meta` sinalizando `evict_flag` entre 6a (`k_qw4_scache_mh_update`) e 6b (`k_qw4_scache_mh_biorth_update`) |
| `SCAR_QW4_SC_META_KV_BCNT_OFF` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset `0u` de `bcnt` no bloco por cabeça KV de `d_sc_meta` (`scar_qw4_containers.c` + `scar_infer_shaders.metal`) |
| `SCAR_QW4_SC_META_KV_SEMA_OFF` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset `1u` de `surp_ema` (bits f32) no bloco por cabeça KV de `d_sc_meta` (`scar_qw4_containers.c` + `scar_infer_shaders.metal`) |
| `SCAR_QW4_SC_META_KV_GINV_VALID_OFF` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset `2u` da flag de validade de `G_inv` (`0` = reconstruir via Cholesky, `1` = Woodbury pronto; zerado em `SCARQW4S` load) |
| `SCAR_QW4_SC_META_KV_GINV_WRITES_OFF` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset `3u` do contador de escritas Woodbury de `G_inv` (dispara refresh periódico Cholesky a cada `64` escritas) |
| `scar_core_qw4_biorth_woodbury_alpha_ok_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Predicado canônico fail-closed do denominador de Schur `alpha >= 0.25 * lam` para atualização Woodbury $\mathcal{O}(M^2)$ (`Metal MSL` + `test_metal_phase1.mm`) |
| `scar_core_qw4_biorth_woodbury_diag_ok_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Predicado canônico fail-closed da diagonal `(G_inv)_{ii} in (0, 1.25 / lam]` para saúde de Woodbury (`Metal MSL` + `CUDA` + `test_metal_phase1.mm`) |
| `scar_core_qw4_biorth_woodbury_offdiag_ok_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Predicado canônico fail-closed Cauchy–Schwarz SPD fora da diagonal `|(G_inv)_{ij}| <= 1.25 / lam` para saúde de Woodbury (`Metal MSL` + `test_metal_phase1.mm`) |
| `SCAR_BIORTH_CHOL_DIAG_SQ_MIN_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso `1e-12f` de diagonal quadrática Cholesky/Woodbury em FP32 (`scar_math_2e_core.inc` + `scar_infer_shaders.metal`) |
| `SCAR_QW4_BIORTH_WOODBURY_DIAG_MAX_RATIO_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Fator de margem `1.25f` sobre `1/lam` nos predicados SPD diagonal e fora-da-diagonal de Woodbury (`scar_core_qw4_biorth_woodbury_{diag,offdiag}_ok_f32`) |
| `scar_core_qw4_biorth_dd_is_normal_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Predicado canônico Law-7 `[2^-24, 1e6] U {0}` para caminho rápido 48-bit DD de Gram/Polos Biorth (`Metal MSL` + `test_metal_phase1.mm`) |
| `SCAR_PROPER_TIME_BASE_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Base de frequência `1000.0f` do tempo próprio planar `SO(2)` (`scar_core_so2_inv_freq_base_f32` + `scar_core_proper_time_inv_freq_f32`) |
| `scar_core_ghost_clamp_penalty_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Clamp de penalidade anti-loop do `Ghost-Jump` |
| `scar_core_ghost_temp_denom_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Denominador seguro de temperatura no `Ghost-Jump` |
| `scar_core_ghost_trans_conf_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Confiança de transição do lookahead `VirtualGhostJumpDelta` |
| `SCAR_OBLIQUE_PROJ_MAX_RANK` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Posto máximo `256u` do projetor oblíquo `Behrens–Scharf` |
| `SCAR_V1_NULLSPACE_TRACE_EPS_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Piso de traço de covariância `Block-64` no subespaço nulo `V1` |
| `SCAR_BIORTH_LAMBDA_DEFAULT_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Regularização padrão `1e-3` FP64 da roda dupla biortogonal |
| `SCAR_BIORTH_CHOL_DIAG_SQ_MIN_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Piso de diagonal quadrática Cholesky biortogonal em FP64 |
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
| `SCAR_SCACHE_COS_INIT_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Sentinela `-2.0f` estritamente abaixo do cosseno `[-1, 1]` para inicialização determinística `max_cos`/`max_sup` (C99 + CUDA + Metal MSL) |
| `scar_dev_unit_proj_grad_f32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Pullback tangente unitário `((g - dot_gu * u) * inv_n)` FP64->FP32 (`10×` em `Behrens–Scharf`/1-hop/`Tri-Compass`/`h_origin` bwd) |
| `scar_dev_mat8_dot128_f64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Produto interno cooperativo 128T de 8 linhas em `.shared` puro (`2` barreiras vs `16`; `Behrens–Scharf` fwd + `GoldenSlice` fwd/bwd, `4×` em `.cuh`/`.cu`) |
| `scar_dev_mat8_sub_elem_f64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Subtração elemento-a-elemento de projeção rank-8 `base - sum_k coeff8[k] * mat8[k, d]` (`8×` em `.cuh`/`.cu`) |
| `scar_block64_nullspace_projector_from_cov_f32` | `native/include/scar_operator_core.h` | C11 (`libscar_codec`, `scar_lean_cpu.c`) | Projetor nulo Kalman Block-64 escala-invariante `2^E`-prescaled Cholesky (`5.6e-41f .. FLT_MAX`) |
| `SCAR_MH_HEAD_DIM` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Dimensão fixa por cabeça `64u` do `SCache` Multi-Head Block-Diagonal (`M5.14b`) |
| `SCAR_MH_STAGE_RES_SCALE_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Escala residual `0.5f` dos estágios internos intercalados `Pure-MH-WY` (`M5.14b`) |
| `scar_core_mh_geometry_valid` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Validador único fail-closed `d_bus == d_key == G * 64` do modo `SCACHE_MH` (`M5.14b`) |
| `scar_core_wy_head_key_dim` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Largura de chave por cabeça (`64u` em MH, `d_key` em legado) compartilhada por C99/Metal/CUDA (`M5.14b`) |
| `scar_core_wy_head_key_off` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset de chave por cabeça (`g * 64u` em MH, `0u` em legado) compartilhado por C99/Metal/CUDA (`M5.14b`) |
| `scar_core_wy_gamma_ex_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Retenção contrativa `WY` unificada MH (`tau in [4..8192]`) vs legado (`M5.14b`) |
| `scar_core_wy_bus_channel_ex` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Mapeamento único `(g, s) -> canal` contíguo (`g*64+s`) em MH vs intercalado em legado (`M5.14b`) |
| `scar_core_ring_should_write_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Predicado unificado de escrita no `SlidingRing` (`M5.14b`, C99/Metal/CUDA) |
| `scar_wy_bus_channel_ex` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Wrapper C/C++/CUDA de `scar_core_wy_bus_channel_ex` (`M5.14b`) |
| `SCAR_QW4_USCAR_INJ_SCALE_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Escala de injeção `.uscar v2` (`0.5f`) compartilhada entre C99 (`scar_qw4_engine_cpu.c`) e Metal (`k_qw4_elem_op` `mode==5u`, Wave D1) |
| `SCAR_QW4_USCAR_TARGET_GAIN_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto trust-region RMS (`0.25f`) de alvos causais `remember_tokens` (C99 + Metal, Wave D1) |
| `SCAR_QW4_USCAR_REMEMBER_KAPPA_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limiar cosseno padrão (`0.25f`) de cartuchos Online RRR (`scar_qw4_agent.c` + C99 + Metal, Wave D1) |
| `SCAR_QW4_USCAR_RIDGE_LAMBDA_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Regularização ridge padrão (`0.05f`) de cartuchos Online RRR (`scar_qw4_agent.c` + C99 + Metal, Wave D1) |
| `SCAR_QW4_USCAR_MAX_OBS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `64u` de observações Online RRR garantindo caminho Dual Thin-QR `< 3 ms` em `D=2048` (C99 + Metal, Wave D1) |
| `SCAR_QW4_USCAR_DEFAULT_RANK` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Posto padrão `8u` de cartuchos `.uscar v2` (`scar_qw4_agent.c` + `tool_common.h` + C99 + Metal, Wave D1) |
| `SCAR_QW4_SC_USCAR_BIT_QUERY` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Bit `1u` de `ScarGpuQw4ScacheParams.has_uscar` habilitando cálculo `qu_D` (MSL + Metal, Wave D1) |
| `SCAR_QW4_SC_USCAR_BIT_DRAIN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Bit `2u` de `ScarGpuQw4ScacheParams.has_uscar` habilitando gravação Zero-Sync de evicções Biorth (MSL + Metal, Wave D1) |
| `SCAR_QW4_RRR_DRAIN_RING_CAP` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Capacidade saturante por cabeça KV (`64u`) do anel de drain `Biorth -> .uscar v2` (C99 + MSL + Metal, Wave D1) |
| `SCAR_QW4_RRR_DRAIN_MIN_BATCH` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Lote mínimo padrão (`8u`) para disparo de drain Online RRR (C99 + Metal + `scar_qw4_serve.c`, Wave D1) |
| `SCAR_QW4_RRR_DRAIN_RING_HASHES` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Número de hashes rotativos (`8u`) do anel de drain automático (C99 + Metal, Wave D1) |
| `SCAR_QW4_RRR_DRAIN_HASH_BASE` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Base reservada `0x5252524452414940ULL` de cartuchos auto-RRR (C99 + Metal + `scar_qw4_agent.c` + testes, Wave D1) |
| `SCAR_QW4_RRR_DRAIN_HASH_MASK` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Máscara `0xFFFFFFFFFFFFFFF8ULL` de proteção do namespace reservado auto-RRR (`scar_qw4_agent.c` + testes, Wave D1) |
| `scar_core_qw4_uscar_anchor_sc_ord` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Camada âncora canônica a `3/4` de profundidade (`(3*(N-1))/4`, C99 + Metal, Wave D1) |
| `UScarStatsV2` | `native/include/scar_api.h` | C11 / C++20 | Struct de estatísticas Law-1 verificadas de store `.uscar v2` (`scar_uscar_v2.c` + C99 + Metal + `serve` + testes, Wave D1) |
| `uscar_v2_get_stats` | `native/include/scar_api.h` | C11 / C++20 | Consulta fail-closed de `UScarStatsV2` + `state_fp` (`scar_uscar_v2.c` + C99 + Metal + testes, Wave D1) |
| `scar_qw4_build_causal_fact_targets_f32` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Síntese causal de alvos por média-sufixo linear + teto RMS trust-region (zero Softmax/exp; `scar_qw4_containers.c` + C99 + Metal + testes, Wave D1) |
| `scar_qw4_gqa_lift_kv_to_d_f32` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Elevação adjunta GQA `(k_ev, v_ev) -> (q_D, y_D)` normalizada `2^E` (`scar_qw4_containers.c` + Gate 30, Wave D1) |
| `SCAR_QW4_USCAR_REMEMBER_MAX_TOKENS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `1024u` de tokens em `remember_tokens` (C99 + Metal + `serve`, Wave D1) |
| `scar_core_qw4_rrr_drain_rec_floats` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Stride único `2*hd + 2` de registro do anel drain Biorth (C99 + Metal + MSL, Wave D1) |
| `scar_core_qw4_uscar_cap_row_floats` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Stride único `2*D + 4` de linha de captura Online RRR (Metal + MSL, Wave D1) |
| `scar_qw4_drain_biorth_ring_to_uscar` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Helper único de drain Biorth -> `.uscar v2` + proteção full-store (`scar_qw4_containers.c` + C99 + Metal + CUDA, Wave D1/2B) |
| `SCAR_QW4_WFAST_LR_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Taxa fixa `0.25f` de atualização `W_fast` em `SCache MH` (`C99` + `MSL` + `CUDA`, Step 2B) |
| `scar_core_qw4_biorth_sal_ema_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | EMA canônico de saliência `BiorthogonalDualWheel` (`C99` + `MSL` + `CUDA`, Step 2B) |
| `scar_core_qw4_ring_age_u32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Idade circular exata de slot no `SlidingRing` (`C99` + `MSL` + `CUDA`, Step 2B) |
| `SCAR_QW4_BIORTH_WOODBURY_REFRESH_PERIOD` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Período `64u` de refresh Cholesky anti-drift de `G_inv` (`MSL` + `CUDA`, promovido Step 2B) |

### Estado 2 — Uso Único (`<= 1` uso direto ou `1` TU local, Alvo de Promoção Definido)
| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `SCAR_QW4_BIORTH_SPAN_MOM_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (momento causal FIR `0.70f`, `1×` interno em `scar_core_qw4_biorth_sal_ema_f32`; promover no 2º uso direto) |
| `SCAR_QW4_BIORTH_RECALL_BOOST_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (reforço suave `0.05f`, `1×` interno em `scar_core_qw4_biorth_recall_boost_f32`; promover no 2º uso direto) |
| `SCAR_BEHRENS_CALIB_GRAM_RIDGE_F64` | `native/include/scar_math_2e.h` | Já em `scar_math_2e.h` (`1×` em `uvv_titan_engine.cu`; promover no 2º calibrador) |
| `scar_wy_subspace_row_from_channel` | `native/include/scar_model_layout.h` | Já em `scar_model_layout.h` (oráculo exclusivo de teste `test_c99_phase0.c`, `0` chamadores de produção) |
| `scar_dev_scache_ring_weights128_f32` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (wrapper fino `128T` sobre `scar_dev_scache_ring_weights_warp_f32<128>`, `1×` em `uvv_titan_engine.cu` Ghost-Jump) |
| `scar_dev_scache_biorth_weights128_f32` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (wrapper fino `128T` sobre `scar_dev_scache_biorth_weights_warp_f32<128>`, `1×` em `uvv_titan_engine.cu` Ghost-Jump) |
| `scar_sc2_uscar_slot_obs_cos` | `native/src/c99/scar_scientific_scache_proj.c` | `native/include/scar_codec_internal.h` (se recall parcial mascarado `.uscar v2` for usado fora do módulo científico) |
| `scar_lean_wy_advance_chunk_f32` | `native/src/c99/scar_lean_cpu.c` | `native/include/scar_operator_core.h` (avanço de chunk `Chunkwise WY` para checkpointing $\mathcal{O}(1)$ 12-slots, local em `scar_lean_cpu.c`) |
| `SCAR_WY_BETA_BASE_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`0.15f`, `1×` em `scar_core_wy_beta_f32`) |
| `SCAR_BIORTH_CHOL_DIAG_MIN_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`1e-6f`, `1×` em `scar_codec_simd.c`) |
| `SCAR_BEHRENS_INIT_DAMP_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`1×` em `scar_container.c`) |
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
| `SCAR_GOLDEN_GRAD_CLAMP_F32` | `native/include/scar_math_2e_core.inc` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_core_wy_gamma_f32` | `native/include/scar_math_2e_core.inc` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_BEHRENS_CALIB_PIVOT_MIN_F64` | `native/include/scar_math_2e.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_BEHRENS_CALIB_INV_MAX_F64` | `native/include/scar_math_2e.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_GOLDEN_CALIB_PHASE_F32` | `native/include/scar_math_2e.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_behrens_scharf_clean128_inplace` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_coop128_reduce_sum8_f64` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_V1_NULLSPACE_RIDGE_ALPHA_F64` | `native/include/scar_math_2e.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `cuda_bus_concat_hf_hw` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `cuda_scache_mh_inner_bus_inject_fwd` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `cuda_scache_mh_inner_accum_dx_hf_hw` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_WY_CKPT_SLOTS_DEFAULT` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_wy_use_tiled16` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_rrr_per_batch_work_floats` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_RING_BANDED_TILE_Q` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_biorth_cos_better` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_biorth_unpack_max_u64` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_BIORTH_INACTIVE_EXP` | `native/include/scar_math_2e_core.inc` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_BIORTH_EXP_CLAMP` | `native/include/scar_math_2e_core.inc` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_BIORTH_KAPPA_F32` | `native/include/scar_math_2e_core.inc` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_BEHRENS_GRAD_CLAMP_F32` | `native/include/scar_math_2e_core.inc` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_BEHRENS_UTILDE_NORM_MAX_F64` | `native/include/scar_math_2e.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_BEHRENS_CALIB_ROW_NORM_MAX_F64` | `native/include/scar_math_2e.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_BEHRENS_CALIB_BIORTH_TOL_F64` | `native/include/scar_math_2e.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_BEHRENS_OBLIQUE_LR_SCALE_F64` | `native/include/scar_math_2e.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_GOLDEN_STIEFEL_LR_SCALE_F64` | `native/include/scar_math_2e.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_BIORTH_CHOL_DIAG_MIN_F64` | `native/include/scar_math_2e.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_goldenslice_project128_f32` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_proper_time_so2_rotate_block64_f32` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_tricompass_build128_f32` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_scache_ring_weights_warp_f32` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_scache_biorth_weights_warp_f32` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_find_batch_for_pulse` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_core_wy_decay_slope_ex_f32` | `native/include/scar_math_2e_core.inc` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_warp_unit64_f32` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_warp_unit64_bwd_f32` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `cuda_scache_mh_inner_prep_qkv_fwd` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `cuda_scache_mh_inner_bus_uninject_and_sat_bwd` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `cuda_scache_mh_inner_prep_qkv_bwd` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_WY_CKPT_SLOTS_LEGACY` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_WY_CKPT_RSV_SLOTS` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_WY_CKPT_SLOTS_MIN` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_wy_clamp_chunk_size` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_wy_default_ckpt_slots` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_wy_effective_bwd_chunk_size` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_wy_ckpt_plan` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_BIORTH_BUCKET_SMEM_MAX` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_scache_use_split_rb_fast` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_biorth_hash_bucket` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_QW4_WF_UNCERT_GAIN_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`0.08f`, `1×` em `scar_core_qw4_wfast_gate_f32`; promover no 2º consumidor direto) |
| `SCAR_QW4_BIORTH_WOODBURY_ALPHA_MIN_RATIO_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`0.25f`, `1×` em `scar_core_qw4_biorth_woodbury_alpha_ok_f32`) |
| `SCAR_QW4_BIORTH_DD_ABS_MAX_BITS` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`0x49742400u` = `1e6f`, `1×` em `scar_core_qw4_biorth_dd_is_normal_f32`) |
| `SCAR_QW4_RRR_DRAIN_REC_META_FLOATS` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`2u`, `1×` em `scar_core_qw4_rrr_drain_rec_floats`, Wave D1) |
| `SCAR_QW4_USCAR_CAP_ROW_PAD_FLOATS` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`4u`, `1×` em `scar_core_qw4_uscar_cap_row_floats`, Wave D1) |
| `SCAR_QW4_USCAR_DRAIN_GAIN_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`0.20f`, `1×` em `scar_qw4_drain_biorth_ring_to_uscar`, Wave D1) |

### Estado 3 — Dívida DRY Aberta
- **0 itens.**
