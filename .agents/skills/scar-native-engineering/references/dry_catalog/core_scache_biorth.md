# Catálogo DRY — Core — `SCache` $\mathcal{O}(1)$, `Chunkwise WY`, `Biorthogonal`, `Behrens–Scharf`, `GoldenSlice` & `Ghost-Jump`

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `CORE3`** · **`144` Estado 1 + `32` Estado 2 = `176` símbolos (`0` Estado 3)**

### Estado 1 — Canônico Compartilhado (`>= 2` usos ativos)

| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `SCAR_WY_DECAY_SLOPE_F32` | `native/include/core/scar_math_2e_core.inc` | All | Inclinação `0.02f` da retenção `Chunkwise WY` |
| `SCAR_WY_GAMMA_MIN_F32` | `native/include/core/scar_math_2e_core.inc` | All | Piso `0.5f` de retenção `Chunkwise WY` |
| `SCAR_WY_GAMMA_MAX_F32` | `native/include/core/scar_math_2e_core.inc` | All | Teto contrativo `1.0f` de retenção `Chunkwise WY` (estabilidade espectral $\|\gamma_g\|\le 1$) |
| `SCAR_WY_BETA_SPAN_F32` | `native/include/core/scar_math_2e_core.inc` | All | Amplitude `0.85f` de escrita `beta` do `Chunkwise WY` |
| `SCAR_KEY_1HOP_CUR_W_F32` | `native/include/core/scar_math_2e_core.inc` | All | Peso `0.72f` da chave atual no binding 1-hop causal |
| `SCAR_KEY_1HOP_PREV_W_F32` | `native/include/core/scar_math_2e_core.inc` | All | Peso `0.28f` da chave anterior rotacionada no binding 1-hop |
| `SCAR_KEY_1HOP_ROLL_SHIFT` | `native/include/core/scar_math_2e_core.inc` | All | Deslocamento `7u` da chave anterior no binding 1-hop |
| `SCAR_RING_KAPPA_F32` | `native/include/core/scar_math_2e_core.inc` | All | Horizonte `0.035f` do anel deslizante de calota esférica |
| `SCAR_RING_WSUM_EPS_F32` | `native/include/core/scar_math_2e_core.inc` | All | Piso `1e-6f` de soma de pesos do `SlidingRing` |
| `SCAR_BIORTH_HASH_BITS` | `native/include/core/scar_math_2e_core.inc` | All | Bits `8u` de hash por bucket da roda dupla biortogonal |
| `SCAR_BIORTH_HASH_STRIDE` | `native/include/core/scar_math_2e_core.inc` | All | Passo `8u` de projeção hash da roda dupla biortogonal |
| `SCAR_BIORTH_LAMBDA_DEFAULT_F32` | `native/include/core/scar_math_2e_core.inc` | All | Regularização padrão `1e-3f` da roda biortogonal em FP32/MSL |
| `SCAR_BIORTH_LAMBDA_MIN_F32` | `native/include/core/scar_math_2e_core.inc` | All | Piso `1e-6f` de regularização `biorth_lambda` |
| `SCAR_BIORTH_SELF_GAIN_MIN_F32` | `native/include/core/scar_math_2e_core.inc` | All | Piso `1e-6f` de ganho próprio da roda biortogonal |
| `SCAR_BIORTH_ACTIVE_EXP_FLOOR` | `native/include/core/scar_math_2e_core.inc` | All | Piso `-100000000` de expoente de slot biortogonal ativo |
| `SCAR_BIORTH_UNIT_EXP_BAND` | `native/include/core/scar_math_2e_core.inc` | All | Banda `2` de expoente unitário para fast-path biortogonal |
| `SCAR_BIORTH_HGATE_GAIN_F32` | `native/include/core/scar_math_2e_core.inc` | All | Ganho `2.0f` do portão da roda dupla biortogonal |
| `SCAR_BIORTH_DUAL_CLAMP_MAX_F32` | `native/include/core/scar_math_2e_core.inc` | All | Teto `1.5f` de coeficiente dual biortogonal |
| `SCAR_BIORTH_SAL_DECAY_F32` | `native/include/core/scar_math_2e_core.inc` | All | Fator de decaimento `0.995f` de saliência por visita de bucket na roda dupla biortogonal (anti-congelamento) |
| `SCAR_CTRL_PROMPT_START_U8` | `native/include/core/scar_math_2e_core.inc` | All | Byte de controle `0x02u` de início de prompt (`Tri-Compass`) |
| `SCAR_CTRL_PROMPT_END_U8` | `native/include/core/scar_math_2e_core.inc` | All | Byte de controle `0x03u` de fim de prompt (`Tri-Compass`) |
| `SCAR_CTRL_DOC_END_U8` | `native/include/core/scar_math_2e_core.inc` | All | Byte de controle `0x04u` (`EOT`) de fronteira de documento em `.scarshard` (reset de lane `SCache` em `scar_corpus_ppmi.c`) |
| `SCAR_USCAR_TOP_M_MAX` | `native/include/core/scar_math_2e_core.inc` | All | Teto `6u` de buckets roteados por consulta `.uscar v2` (multi-probe `Tsallis-1.5`) |
| `SCAR_USCAR_CTRL_HIT_IDX` | `native/include/core/scar_math_2e_core.inc` | All | Índice `SCAR_USCAR_TOP_M_MAX` (`6u`) do acumulador `row_hit` em `s_ctrl_u`/`s_ctrl` |
| `SCAR_USCAR_CTRL_WORDS` | `native/include/core/scar_math_2e_core.inc` | All | Tamanho `7u` words (`SCAR_USCAR_TOP_M_MAX + 1u`) de `s_ctrl_u`/`s_ctrl` em `msl_uscar_v2_query_row_o1`, Titan e CUDA `.uscar v2` |
| `scar_core_uscar_range_ok_u64` | `native/include/core/scar_math_2e_core.inc` | All | Guarda GPU/CPU de limites e alinhamento `[off, off+len) <= byte_len` (`off >= 64`) para `.uscar v2` |
| `scar_core_uscar_e8_code_n2_u32` | `native/include/core/scar_math_2e_core.inc` | All | Norma quadrada inteira exata do código E8 (`0 -> 0`, `1..240 -> 8`, `241..255 -> 18`) |
| `scar_core_uscar_e8_cos_from_dot_f32` | `native/include/core/scar_math_2e_core.inc` | All | Cosseno exato `dot / sqrt(n2_int)` fail-closed (`-FLT_MAX` se `n2_int == 0` ou NaN) |
| `scar_core_uscar_bkt_topk_insert` | `native/include/core/scar_math_2e_core.inc` | All | Inserção ordenada top-m (`<= 6`) de buckets `.uscar v2` com desempate determinístico por menor ID |
| `scar_core_uscar_bkt_tsallis_mask_u32` | `native/include/core/scar_math_2e_core.inc` | All | Máscara esparsa `Tsallis-1.5` (`beta = 8.0f`, top-1 sempre ativo) para multi-probe de buckets `.uscar v2` |
| `SCAR_GOLDEN_SLICE_ROWS` | `native/include/core/scar_math_2e_core.inc` | All | Posto `8u` do subespaço `GoldenSlice` `U_lang` |
| `SCAR_BEHRENS_RANK` | `native/include/core/scar_math_2e_core.inc` | All | Posto `8u` do projetor oblíquo `Behrens–Scharf` |
| `SCAR_BEHRENS_TOTAL_ROWS` | `native/include/core/scar_math_2e_core.inc` | All | Total `16u` linhas (`[U_tilde_J ; U_J]`) de `BEHRENS_SCHARF` |
| `SCAR_TRICOMPASS_BUS_MIX_F32` | `native/include/core/scar_math_2e_core.inc` | All | Peso `0.20f` de injeção do `Tri-Compass` no `SCache` |
| `SCAR_PROPER_TIME_BLOCK_DIM` | `native/include/core/scar_math_2e_core.inc` | All | Dimensão `64u` de bloco planar `SO(2)` do tempo próprio |
| `SCAR_PROPER_TIME_CLAMP_F32` | `native/include/core/scar_math_2e_core.inc` | All | Clamp `1.0e6f` do acumulador de tempo próprio |
| `SCAR_GHOST_MAX_BRANCHES` | `native/include/core/scar_math_2e_core.inc` | All | Teto `64u` de ramos especulativos no `Ghost-Jump` |
| `SCAR_GHOST_MAX_HORIZON` | `native/include/core/scar_math_2e_core.inc` | All | Teto `32u` passos de horizonte no `Ghost-Jump` |
| `SCAR_GHOST_MAX_VIRT_DELTAS` | `native/include/core/scar_math_2e_core.inc` | All | Teto `34u` deltas virtuais em `VirtualGhostJumpDelta` |
| `SCAR_GHOST_PREFIX_HIST_MAX` | `native/include/core/scar_math_2e_core.inc` | All | Janela `16u` de histórico de prefixo no `Ghost-Jump` |
| `SCAR_GHOST_FLOW_RANK_CAP` | `native/include/core/scar_math_2e_core.inc` | All | Teto `8u` de posto de fluxo no `Ghost-Jump` |
| `SCAR_GHOST_PENALTY_MAX_F32` | `native/include/core/scar_math_2e_core.inc` | All | Teto `1.0e6f` da penalidade anti-loop do `Ghost-Jump` |
| `SCAR_GHOST_HPREV_N2_MIN_F32` | `native/include/core/scar_math_2e_core.inc` | All | Piso `1e-8f` de norma quadrática de `h_prev` no anti-loop |
| `SCAR_GHOST_VIRT_SURPRISE_F32` | `native/include/core/scar_math_2e_core.inc` | All | Surpresa virtual `0.50f` do lookahead `Ghost-Jump` |
| `SCAR_GHOST_LOOP_KAPPA_F32` | `native/include/core/scar_math_2e_core.inc` | All | Horizonte `0.78f` anti-loop cosseno de estado no `Ghost-Jump` |
| `SCAR_GHOST_NGRAM_LONG_LEN` | `native/include/core/scar_math_2e_core.inc` | All | Comprimento `6u` de ciclo de frase anti-loop no `Ghost-Jump` |
| `SCAR_GHOST_NGRAM_SHORT_LEN` | `native/include/core/scar_math_2e_core.inc` | All | Comprimento `4u` de ciclo curto anti-loop no `Ghost-Jump` |
| `SCAR_GHOST_NGRAM_SHORT_WIN` | `native/include/core/scar_math_2e_core.inc` | All | Janela `16u` para ciclo curto de 4 bytes no `Ghost-Jump` |
| `SCAR_GHOST_VAL_POLE_W_F32` | `native/include/core/scar_math_2e_core.inc` | All | Peso `0.25f` de alinhamento com `VALUE_POLE` no `Ghost-Jump` |
| `scar_core_wy_decay_slope_g_f32` | `native/include/core/scar_math_2e_core.inc` | All | Inclinação geométrica multi-escala `0.02 * 4^(-min(g,4))` por subespaço `WY` |
| `scar_core_wy_gamma_g_f32` | `native/include/core/scar_math_2e_core.inc` | All | Retenção multi-escala contrativa $\text{clamp}(1.0 - s_g\,\beta,\, 0.5,\, 1.0)$ do `Chunkwise WY` |
| `scar_core_rrr_energy_denom_ex_f32` | `native/include/core/scar_math_2e_core.inc` | All | Denominador de energia `RRR` invariante em dimensão (legado) e invariante em `H` (`MH`) |
| `scar_core_rrr_energy_denom_f32` | `native/include/core/scar_math_2e_core.inc` | All | Wrapper legado (`is_mh=0`) de `scar_core_rrr_energy_denom_ex_f32` |
| `scar_core_ghost_penalized_score_f32` | `native/include/core/scar_math_2e_core.inc` | All | Avaliador único de logit penalizado anti-loop `Ghost-Jump` sanitizado |
| `scar_core_wy_beta_f32` | `native/include/core/scar_math_2e_core.inc` | All | Taxa de escrita $\beta$ modulada por surpresa |
| `scar_core_wy_bus_channel` | `native/include/core/scar_math_2e_core.inc` | All | Mapeamento canônico `(g, s) -> canal` no barramento `d_bus` |
| `scar_core_biorth_hgate_f32` | `native/include/core/scar_math_2e_core.inc` | All | Portão de horizonte da roda dupla biortogonal |
| `scar_core_biorth_clamp_dual_f32` | `native/include/core/scar_math_2e_core.inc` | All | Clamp seguro de coeficiente dual biortogonal |
| `scar_core_decay_salience_f32` | `native/include/core/scar_math_2e_core.inc` | All | Decaimento sanitizado FTZ-imune de saliência (`decay <= 1.0`, flush `< 1e-30f -> 0.0f`) |
| `scar_core_biorth_decay_salience_f32` | `native/include/core/scar_math_2e_core.inc` | All | Decaimento sanitizado FTZ-imune (`0.995f`, delega a `scar_core_decay_salience_f32`) de saliência na roda dupla biortogonal |
| `scar_core_clamp_proper_time_f32` | `native/include/core/scar_math_2e_core.inc` | All | Clamp de tempo próprio planar `SO(2)` |
| `scar_core_proper_time_inv_freq_f32` | `native/include/core/scar_math_2e_core.inc` | All | Frequência inversa planar `SO(2)` por bloco (delega a `scar_core_so2_inv_freq_base_f32`) |
| `scar_core_so2_angle_u32_f32` | `native/include/core/scar_math_2e_core.inc` | All | Redução exata Cody-Waite $2\pi$ em FP32 para ângulo `SO(2)` de `uint32_t step` (`0..UINT32_MAX`) |
| `scar_core_so2_rotate_pair_f32` | `native/include/core/scar_math_2e_core.inc` | All | Rotação planar `SO(2)` overflow-safe (`amax > 1e37f`) de par `(x0, x1)` |
| `SCAR_BIORTH_CHOL_DIAG_SQ_MIN_F32` | `native/include/core/scar_math_2e_core.inc` | All | Piso `1e-12f` de diagonal quadrática Cholesky/Local-16 Biorth em FP32 |
| `SCAR_BIORTH_CHOL_DIAG_MIN_F32` | `native/include/core/scar_math_2e_core.inc` | All | Piso `1e-6f` de pivô diagonal Cholesky em FP32 (`scar_codec_simd.c` + `local_chol_{backsolve,solve,inv_diag}`) |
| `SCAR_PROPER_TIME_BASE_F32` | `native/include/core/scar_math_2e_core.inc` | All | Base de frequência `1000.0f` do tempo próprio planar `SO(2)` |
| `scar_core_ghost_clamp_penalty_f32` | `native/include/core/scar_math_2e_core.inc` | All | Clamp de penalidade anti-loop do `Ghost-Jump` |
| `scar_core_ghost_temp_denom_f32` | `native/include/core/scar_math_2e_core.inc` | All | Denominador seguro de temperatura no `Ghost-Jump` |
| `scar_core_ghost_trans_conf_f32` | `native/include/core/scar_math_2e_core.inc` | All | Confiança de transição do lookahead `VirtualGhostJumpDelta` |
| `SCAR_OBLIQUE_PROJ_MAX_RANK` | `native/include/core/scar_math_2e_core.inc` | All | Posto máximo `256u` do projetor oblíquo `Behrens–Scharf` |
| `SCAR_V1_NULLSPACE_TRACE_EPS_F64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Piso de traço de covariância `Block-64` no subespaço nulo `V1` |
| `SCAR_BIORTH_LAMBDA_DEFAULT_F64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Regularização padrão `1e-3` FP64 da roda dupla biortogonal |
| `SCAR_BIORTH_CHOL_DIAG_SQ_MIN_F64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Piso de diagonal quadrática Cholesky biortogonal em FP64 |
| `scar_proper_time_inv_freq` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Frequência inversa planar `SO(2)` por bloco em C/C++/CUDA |
| `SCAR_GHOST_ARENA_MAGIC` | `native/include/core/scar_operator_core.h` | C/C++/CUDA | Magic canônico `0x53434152474A4D50ULL` (`"SCARGJMP"`) de `ScarGhostArenaHeader` |
| `scar_bus_state_compute_layout` | `native/include/core/scar_operator_core.h` | C/C++/CUDA | Layout único $\mathcal{O}(1)$ da arena `ScarBusStateO1` (CPU/Metal/CUDA) |
| `scar_bus_state_bind_arena` | `native/include/core/scar_operator_core.h` | C/C++/CUDA | Ligação determinística dos ponteiros de `ScarBusStateO1` |
| `scar_bus_state_validate` | `native/include/core/scar_operator_core.h` | C/C++/CUDA | Validador fail-closed de alinhamento/bounds/disjunção/device de `ScarBusStateO1` |
| `scar_ghost_arena_verify_header` | `native/include/core/scar_operator_core.h` | C/C++/CUDA | Validador Lei 1 de 10 spans disjuntos de `ScarGhostArenaHeader` |
| `scar_goldenslice_project_f32` | `native/include/core/scar_operator_core.h` | C/C++ | Projeção `GoldenSlice` `I - U_lang^T U_lang` FP64-sanitizada (+ normalização `2^E` opcional; `13×` em C99/Metal/tests) |
| `scar_proper_time_so2_rotate_block64_f32` | `native/include/core/scar_operator_core.h` | C/C++ | Rotação planar `SO(2)` Block-64 de tempo próprio FP64-sanitizada (`+t` fwd / `-t` bwd; `8×` em CPU/Lean/tests) |
| `scar_tricompass_build_f32` | `native/include/core/scar_operator_core.h` | C/C++ | Construtor único C99 de entrada `Tri-Compass` + update `h_prev` |
| `scar_biorth_refresh_duals_2e_f32` | `native/include/core/scar_codec_internal.h` | C/C++ | Atualizador único `2^E` de polos duais biortogonais (FP64 Cholesky) |
| `SCAR_SCACHE_COS_INIT_F32` | `native/include/core/scar_math_2e_core.inc` | All | Sentinela `-2.0f` estritamente abaixo do cosseno `[-1, 1]` para inicialização determinística `max_cos`/`max_sup` |
| `scar_block64_nullspace_projector_from_cov_f32` | `native/include/core/scar_operator_core.h` | C11 (`libscar_codec`, `scar_lean_cpu.c`) | Projetor nulo Kalman Block-64 escala-invariante `2^E`-prescaled Cholesky (`5.6e-41f .. FLT_MAX`) |
| `SCAR_MH_HEAD_DIM` | `native/include/core/scar_math_2e_core.inc` | All | Dimensão fixa por cabeça `64u` do `SCache` Multi-Head Block-Diagonal (`M5.14b`) |
| `SCAR_MH_STAGE_RES_SCALE_F32` | `native/include/core/scar_math_2e_core.inc` | All | Escala residual `0.5f` dos estágios internos intercalados `Pure-MH-WY` (`M5.14b`) |
| `scar_core_mh_geometry_valid` | `native/include/core/scar_math_2e_core.inc` | All | Validador único fail-closed `d_bus == d_key == G * 64` do modo `SCACHE_MH` (`M5.14b`) |
| `scar_core_wy_head_key_dim` | `native/include/core/scar_math_2e_core.inc` | All | Largura de chave por cabeça (`64u` em MH, `d_key` em legado) compartilhada por C99/Metal/CUDA (`M5.14b`) |
| `scar_core_wy_head_key_off` | `native/include/core/scar_math_2e_core.inc` | All | Offset de chave por cabeça (`g * 64u` em MH, `0u` em legado) compartilhado por C99/Metal/CUDA (`M5.14b`) |
| `scar_core_wy_gamma_ex_f32` | `native/include/core/scar_math_2e_core.inc` | All | Retenção contrativa `WY` unificada MH (`tau in [4..8192]`) vs legado (`M5.14b`) |
| `scar_core_wy_bus_channel_ex` | `native/include/core/scar_math_2e_core.inc` | All | Mapeamento único `(g, s) -> canal` contíguo (`g*64+s`) em MH vs intercalado em legado (`M5.14b`) |
| `scar_core_ring_should_write_f32` | `native/include/core/scar_math_2e_core.inc` | All | Predicado unificado de escrita no `SlidingRing` (`M5.14b`) |
| `scar_scache_biorth_recall_unbounded_f32` | `native/include/core/scar_api.h` | C/C++ | Recall biortogonal sem teto com normalização `2^E` |
| `SCAR_USCAR_DEFAULT_KAPPA_F32` | `native/include/core/scar_math_2e_core.inc` | `C11/C++20/CUDA/MSL` | Limiar padrão `0.15f` de vácuo/ressonância `.uscar v2` (`SCache`) |
| `scar_core_ghost_ngram_repeat_score_f32` | `native/include/core/scar_math_2e_core.inc` | `C11/C++20/CUDA/MSL` | Penalidade n-grama/run anti-loop `Ghost-Jump` |
| `scar_core_so2_inv_freq_base_f32` | `native/include/core/scar_math_2e_core.inc` | All | Frequência inversa planar `SO(2)` parametrizada em `base_freq` |
| `scar_core_so2_eff_dim` | `native/include/core/scar_math_2e_core.inc` | All | Dimensão efetiva par `min(cfg_so2_dim, head_dim) & ~1u` de fase planar `SO(2)` em `SCache MH` |
| `scar_core_loo_uniqueness_f32` | `native/include/core/scar_math_2e_core.inc` | All | Unicidade ortogonal exata ridge Behrens–Scharf LOO `1 / sqrt((G+lambda I)^-1_mm)` em `[0, 1]` |
| `scar_core_biorth_cand_score_f32` | `native/include/core/scar_math_2e_core.inc` | All | Pontuador de admissão por energia ortogonal quadrática `r_perp^2 * s_eff` |
| `scar_core_biorth_slot_score_f32` | `native/include/core/scar_math_2e_core.inc` | All | Pontuador de evicção Behrens–Scharf `((u_loo * bsal) * u_loo) * age_f` FTZ/overflow-safe |
| `scar_core_tsallis15_vac_sqrt_k_f32` | `native/include/core/scar_math_2e_core.inc` | All | $\sqrt{\kappa}$ sanitizado para teste exato de vácuo epistêmico pré-`cap_gain` em 1 passo |
| `scar_core_tsallis15_vac_term_f32` | `native/include/core/scar_math_2e_core.inc` | All | Termo exato $\max(\frac{1}{2}z - \frac{1}{2}z_{\max} + \sqrt{\kappa}, 0)^2$ imune a `±FLT_MAX` para vácuo pré-`cap_gain` |
| `scar_core_tsallis15_vac_allows_cap_gain_f32` | `native/include/core/scar_math_2e_core.inc` | All | Predicado canônico fail-closed `isfinite(s_vac) && s_vac <= 1 - 1e-5` de permissão de `cap_gain` pré-vácuo |
| `scar_core_tsallis15_raw_top8_vac_triggers_f32` | `native/include/core/scar_math_2e_core.inc` | All | Certificado epistêmico temperatura-invariante `T=1.0` sobre Top-8 raw (`max_p < kappa` independente de `inv_temp > 1`) |
| `scar_core_biorth_proj_sq_ok_f32` | `native/include/core/scar_math_2e_core.inc` | All | Predicado canônico fail-closed `g^T G^{-1} g ∈ [-1e-4, 1.01]` em chaves unitárias |
| `SCAR_BIORTH_LOCAL_K_MAX` | `native/include/core/scar_math_2e_core.inc` | All | Teto canônico `16u` do subespaço ativo Local-16 Biorth (`0` VRAM $G^{-1}$, C99/Metal/CUDA) |
| `SCAR_BIORTH_LOCAL_VERIFY_MAX` | `native/include/core/scar_math_2e_core.inc` | All | Limite canônico `2u` de verificações preguiçosas exatas de evicção Local-16 (`0` regressão em agulhas stale-low) |
| `scar_core_biorth_local_topk_insert` | `native/include/core/scar_math_2e_core.inc` | All | Inserção determinística Top-16 ordenada por `\|g\|` decrescente com desempate por menor índice (C99/Metal/CUDA) |
| `scar_core_biorth_local_chol_factor_f32` | `native/include/core/scar_math_2e_core.inc` | All | Fatoração Cholesky local `k x k` (`k <= 16`) in-place fail-closed sobre triângulo inferior `G_S + lam*I` |
| `scar_core_biorth_local_chol_backsolve_f32` | `native/include/core/scar_math_2e_core.inc` | All | Retrosubstituição triangular superior in-place `L^T w = y` (`k <= 16`) para reuso `adm_L_valid` sem recomputar Gram/Cholesky (C99/Metal/CUDA) |
| `scar_core_biorth_local_chol_solve_f32` | `native/include/core/scar_math_2e_core.inc` | All | Solucionador triangular in-place local `L y = g` (`proj_sq = \|\|y\|\|^2`) e `L^T w = y` opcional via `backsolve` (`k <= 16`, `*out_proj_sq=0`) |
| `scar_core_biorth_local_chol_inv_diag_f32` | `native/include/core/scar_math_2e_core.inc` | All | Diagonal in-place exata de `(G_S + lam*I)^{-1}` para aperto monotônico de vizinhos (`k <= 16`, 0 arrays auxiliares) |
| `scar_core_biorth_local_new_uloo_f32` | `native/include/core/scar_math_2e_core.inc` | All | Unicidade LOO local `u_loo = clamp(sqrt(lam + r_perp^2), 0, 1)` (zero div, monotônica até `FLT_MAX`) para novo slot ou verificação |
| `scar_core_biorth_local_tighten_uloo_f32` | `native/include/core/scar_math_2e_core.inc` | All | Aperto estritamente monotônico rank-1 de `u_loo` dos vizinhos em `S \ {slot}` (`min(u_old, u_tight)`) |
| `scar_core_biorth_local_verify_worth_it_f32` | `native/include/core/scar_math_2e_core.inc` | All | Predicado exato 5-args branch-and-bound da verificação preguiçosa cobrindo mínimo estrito e empates (`cur_sc == sec_score < cand_score`) |
| `SCAR_BIORTH_KNORM_EXP_BIAS` | `native/include/core/scar_math_2e_core.inc` | All | Bias `256u` do expoente 9-bit empacotado em `sc_biorth_knorm` (`pack`/`unpack`) |
| `scar_core_knorm_pack_u32` | `native/include/core/scar_math_2e_core.inc` | All | Empacotador 0.0-ULP 32-bit `(nm, ne) -> uint32_t` de `||k_rot||_2` em `sc_biorth_knorm` |
| `scar_core_knorm_unpack_f32` | `native/include/core/scar_math_2e_core.inc` | All | Desempacotador branchless 32-bit `uint32_t -> (km, ke)` Law-7 exato |
| `scar_core_knorm_valid_u32` | `native/include/core/scar_math_2e_core.inc` | All | Validador fail-closed de expoente `eb ∈ [108, 392]` em `SCARQW4S v2 \| BIORTH_SLIM` |
| `scar_core_walsh_mask8_f32` | `native/include/core/scar_math_2e_core.inc` | All | Paridade determinística 8-bit `mask8 -> ±1.0f` |
| `scar_core_walsh_sign0_f32` | `native/include/core/scar_math_2e_core.inc` | All | 1º caráter Walsh–Rademacher `H_8` (`+1/-1`) para particionamento de balde Biorth |
| `scar_core_walsh_sign1_f32` | `native/include/core/scar_math_2e_core.inc` | All | 2º caráter Walsh–Rademacher `H_8` para particionamento multi-balde Biorth |
| `scar_core_walsh_sign2_f32` | `native/include/core/scar_math_2e_core.inc` | All | 3º caráter Walsh–Rademacher `H_8` (`0xFF`) ortogonal |
| `scar_core_walsh_sign3_f32` | `native/include/core/scar_math_2e_core.inc` | All | 4º caráter Walsh–Rademacher `H_8` (`0x33`) ortogonal para `kb >= 16` |
| `scar_core_walsh_sign4_f32` | `native/include/core/scar_math_2e_core.inc` | All | 5º caráter Walsh–Rademacher `H_8` (`0x66`) ortogonal para `kb >= 32` |
| `scar_core_walsh_sign5_f32` | `native/include/core/scar_math_2e_core.inc` | All | 6º caráter Walsh–Rademacher `H_8` (`0x11`) ortogonal para `kb >= 64` |
| `scar_core_walsh_sign6_f32` | `native/include/core/scar_math_2e_core.inc` | All | 7º caráter Walsh–Rademacher `H_8` (`0x44`) ortogonal completando todos os `128` baldes `H_8` |
| `scar_core_sanitize_inv_temp_f32` | `native/include/core/scar_math_2e_core.inc` | All | Sanitizador Law-7 bit-a-bit de `inv_temp` (positivo finito ou `1.0f`, compartilhado por C99/Metal/CUDA Stage-1/Stage-3) |
| `scar_core_vec_cos_2e_f32_f16` | `native/include/core/scar_math_2e_core.inc` | All | Cosseno `2^E` Law-7 FTZ/overflow-imune entre vetor FP32 e `BIORTH_FP16` |
| `scar_core_f32_amax_exp_from_bits` | `native/include/core/scar_math_2e_core.inc` | All | Extrator de expoente `2^E` de `amax` por bits IEEE-754 subnormal-safe (`ring_fp16_exp` + `vec_cos_2e`) |
| `scar_core_vec_cos_2e_f32` | `native/include/core/scar_math_2e_core.inc` | All | Cosseno `2^E` Law-7 FTZ/overflow-imune para dedup guardado por valor |
| `UScarStatsV2` | `native/include/core/scar_api.h` | C/C++ | Struct de estatísticas Law-1 verificadas de store `.uscar v2` |
| `uscar_v2_get_stats` | `native/include/core/scar_api.h` | C/C++ | Consulta fail-closed de `UScarStatsV2` + `state_fp` |
| `scar_core_top8_margin_term_f32` | `native/include/core/scar_math_2e_core.inc` | All | Termo overflow-safe `0.5*(z0 - zk)/k_cap` da margem `m_8` |
| `scar_core_top8_margin_finish_f32` | `native/include/core/scar_math_2e_core.inc` | All | Finalizador `2.0 * half_acc` da margem `m_8` |
| `scar_core_adaptive_inv_temp_f32` | `native/include/core/scar_math_2e_core.inc` | All | Multiplicador Zero-Sync `1 + gain / (1 + 6 * m_8)` de auto-temperatura |
| `SCAR_CS_BALL_EPS_F32` | `native/include/core/scar_math_2e_core.inc` | All | Margem relativa `1e-4f` de cota Cauchy-Schwarz e poda `Tsallis-1.5` |
| `SCAR_CS_SAT_CEIL_F32` | `native/include/core/scar_math_2e_core.inc` | All | Teto finito anti-saturação `1.0e37f` em selagem e cota Cauchy-Schwarz |
| `scar_core_cs_ball_upper_bound_f32` | `native/include/core/scar_math_2e_core.inc` | All | Cota superior fail-closed Cauchy-Schwarz com guarda `c_norm` anti-cancelamento (`ScarPhysicalSCacheO1`) |
| `scar_core_tsallis15_can_prune_f32` | `native/include/core/scar_math_2e_core.inc` | All | Predicado exato fail-closed de poda `Tsallis-1.5` `0.0-ULP` (`ScarPhysicalSCacheO1`) |
| `SCAR_BIORTH_DD_ABS_MIN_BITS` | `native/include/core/scar_math_2e_core.inc` | All | Piso normal `0x33800000u` (`2^-24`) 48-bit DD FTZ-imune (fast-paths Metal Local-16 Biorth `pair_cos_thread`/`row_cos_dd`/`verify_scan`/`biorth_update`) |
| `SCAR_BIORTH_DD_ABS_MAX_BITS` | `native/include/core/scar_math_2e_core.inc` | All | Teto normal `0x49742400u` (`1e6f`) 48-bit DD anti-overflow (fast-paths Metal Local-16 Biorth `pair_cos_thread`/`row_cos_dd`/`verify_scan`/`biorth_update`) |

### Estado 2 — Uso Único em Header/Shader Compartilhado (`<= 1` consumidor ativo)

| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `SCAR_BEHRENS_CALIB_GRAM_RIDGE_F64` | `native/include/core/scar_math_2e.h` | Núcleo aberto + overlay `scar_b2b`; promover no 2º calibrador |
| `SCAR_WY_BETA_BASE_F32` | `native/include/core/scar_math_2e_core.inc` | `0.15f`, `1×` em `scar_core_wy_beta_f32` |
| `SCAR_BEHRENS_INIT_DAMP_F32` | `native/include/core/scar_math_2e_core.inc` | `1×` em `scar_sfield_v9.c` |
| `SCAR_GHOST_TRANS_LOGIT_W_F32` | `native/include/core/scar_math_2e_core.inc` | `1×` em `scar_core_ghost_trans_conf_f32` |
| `SCAR_PROJ_CALIB_BETA_SCALE_F32` | `native/include/core/scar_math_2e.h` | Núcleo aberto + overlay `scar_b2b` |
| `scar_core_wy_mh_decay_slope_f32` | `native/include/core/scar_math_2e_core.inc` | LUT periódica 16-entradas log-espaçada $\tau_h \in [4..8192]$, `1×` em `scar_core_wy_decay_slope_ex_f32` |
| `scar_core_cycle_has_interleaved_mem` | `native/include/core/scar_math_2e_core.inc` | Regra canônica de posicionamento intercalado dos estágios internos `L_mem`, `1×` em `scar_sfield_v9.c` |
| `SCAR_GOLDEN_GRAD_CLAMP_F32` | `native/include/core/scar_math_2e_core.inc` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_core_wy_gamma_f32` | `native/include/core/scar_math_2e_core.inc` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_BEHRENS_CALIB_PIVOT_MIN_F64` | `native/include/core/scar_math_2e.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_BEHRENS_CALIB_INV_MAX_F64` | `native/include/core/scar_math_2e.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_GOLDEN_CALIB_PHASE_F32` | `native/include/core/scar_math_2e.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_V1_NULLSPACE_RIDGE_ALPHA_F64` | `native/include/core/scar_math_2e.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_BIORTH_INACTIVE_EXP` | `native/include/core/scar_math_2e_core.inc` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_BIORTH_EXP_CLAMP` | `native/include/core/scar_math_2e_core.inc` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_BIORTH_KAPPA_F32` | `native/include/core/scar_math_2e_core.inc` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_BEHRENS_GRAD_CLAMP_F32` | `native/include/core/scar_math_2e_core.inc` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_BEHRENS_UTILDE_NORM_MAX_F64` | `native/include/core/scar_math_2e.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_BEHRENS_CALIB_ROW_NORM_MAX_F64` | `native/include/core/scar_math_2e.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_BEHRENS_CALIB_BIORTH_TOL_F64` | `native/include/core/scar_math_2e.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_BEHRENS_OBLIQUE_LR_SCALE_F64` | `native/include/core/scar_math_2e.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_GOLDEN_STIEFEL_LR_SCALE_F64` | `native/include/core/scar_math_2e.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_BIORTH_CHOL_DIAG_MIN_F64` | `native/include/core/scar_math_2e.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_core_wy_decay_slope_ex_f32` | `native/include/core/scar_math_2e_core.inc` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_TSALLIS15_VAC_SUM_CEIL_F32` | `native/include/core/scar_math_2e_core.inc` | `1.0f - 1.0e-5f`, `1×` em `scar_core_tsallis15_vac_allows_cap_gain_f32` |
| `SCAR_TSALLIS15_VAC_SUM_TRIG_F32` | `native/include/core/scar_math_2e_core.inc` | `1.0f + 1.0e-5f`, `1×` em `scar_core_tsallis15_raw_top8_vac_triggers_f32` |
| `SCAR_BIORTH_KNORM_EB_MIN` | `native/include/core/scar_math_2e_core.inc` | `108u` = `e=-148`, `1×` em `scar_core_knorm_valid_u32` |
| `SCAR_BIORTH_KNORM_EB_MAX` | `native/include/core/scar_math_2e_core.inc` | `392u` = `e=+136`, `1×` em `scar_core_knorm_valid_u32` |
| `SCAR_CS_PRUNE_MARGIN_F32` | `native/include/core/scar_math_2e_core.inc` | Margem absoluta `1e-3f` em `scar_core_tsallis15_can_prune_f32` |
| `SCAR_USCAR_DEFAULT_TOP_M` | `native/include/core/scar_math_2e_core.inc` | Padrão `2u` em `uscar_v2_create_file_impl` (preserva compatibilidade Titan B2B `<= 2`) |
| `SCAR_USCAR_BKT_TSALLIS_BETA_F32` | `native/include/core/scar_math_2e_core.inc` | Temperatura inversa `8.0f`, `1×` em `scar_core_uscar_bkt_tsallis_mask_u32` |
| `SCAR_USCAR_THETA_SPLIT_MIN_F32` | `native/include/core/scar_math_2e_core.inc` | Piso `0.45f` de split de centroide Data-Adaptive E8, `1×` em `uscar_v2_mint_rrr_cartridge` |

### Estado 3 — Dívida DRY Aberta

- **0 itens.**
