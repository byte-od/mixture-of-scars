# Categoria B — Frontend (`ByteShockFrontEnd`), Ondas, `F2 CSR`, `HEAD_SCALARS` & `Tsallis-1.5`

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `B`** · **`76` Estado 1 + `22` Estado 2 = `98` símbolos (`0` Estado 3)**

## Categoria B — Frontend (`ByteShockFrontEnd`), Ondas, `F2 CSR`, `HEAD_SCALARS` & `Tsallis-1.5`

### Estado 1 — Canônico Compartilhado (Reuso Obrigatório, Zero Bypass)
| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `SCAR_F2_CTRL_BYTE_MAX_U8` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limiar `4u` de byte de controle UTF-8 |
| `SCAR_F2_CTRL_SURPRISE_FLOOR_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso `0.82f` de surpresa para bytes de controle |
| `SCAR_F2_POOL_DECAY_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Decaimento `0.85f` de pooling de pulsos `F2` |
| `SCAR_WAVE_NUM_TAPS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Número de taps causais (`7u`) |
| `SCAR_WAVE_LAGS_INIT` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Inicializador `{ 0, 1, 2, 3, 5, 8, 13 }` |
| `SCAR_WAVE_ROLL_STRIDE` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Passo `7u` de rotação intra-bloco-64 da onda causal |
| `SCAR_WAVE_REP1_SHIFT` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Deslocamento `5u` de harmônica de repetição lag-1 |
| `SCAR_WAVE_REP2_SHIFT` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Deslocamento `13u` de harmônica de repetição lag-2 |
| `SCAR_WAVE_REP3_SHIFT` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Deslocamento `21u` de harmônica de repetição lag-3 |
| `SCAR_WAVE_REP1_W_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Peso `0.42f` de repetição causal lag-1 |
| `SCAR_WAVE_REP2_W_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Peso `0.38f` de repetição causal lag-2 |
| `SCAR_WAVE_REP3_W_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Peso `0.34f` de repetição causal lag-3 |
| `SCAR_MORPHEME_MAX_SPAN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Janela máxima `12u` de morfema causal |
| `SCAR_MORPHEME_ROLL_STRIDE` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Passo `3u` de rotação do acumulador de morfema |
| `SCAR_MORPHEME_DECAY_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Decaimento `0.88f` do span de morfema delimitado |
| `SCAR_MORPHEME_MIX_W_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Peso `0.28f` de mistura do morfema no polo `world` |
| `SCAR_RECENT_BYTES_CAP` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Histórico causal `64u` bytes em `ScarBusStateO1` |
| `SCAR_HS_MIX_FORM` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice `0u` de `HEAD_SCALARS` (`mix_form`) |
| `SCAR_HS_MIX_WORLD` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice `1u` de `HEAD_SCALARS` (`mix_world`) |
| `SCAR_HS_MIX_BUS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice `2u` de `HEAD_SCALARS` (`mix_bus`) |
| `SCAR_HS_HEAD_TEMP` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice `3u` de `HEAD_SCALARS` (`head_temp`) |
| `SCAR_HS_CAP_GAIN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice `4u` de `HEAD_SCALARS` (`cap_gain`) |
| `SCAR_HS_REFLEX_TEMP` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice `5u` de `HEAD_SCALARS` (`reflex_temp`) |
| `SCAR_HS_NGRAM_BASE` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Base `6u` (`[6..12]`) dos pesos multi-escala de onda |
| `SCAR_HS_TIER_WY` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice `13u` de `HEAD_SCALARS` (`tier_wy`) |
| `SCAR_HS_TIER_RING` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice `14u` de `HEAD_SCALARS` (`tier_ring`) |
| `SCAR_HS_TIER_BIORTH` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice `15u` de `HEAD_SCALARS` (`tier_biorth`) |
| `SCAR_HS_COUNT` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Tamanho canônico `16u` de `HEAD_SCALARS` |
| `SCAR_HEAD_HF_RAW_SKIP_W_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Peso `0.25f` de skip `hf_raw` no readout `hf_byte` |
| `SCAR_CAP_MARGIN_TOP_K` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Cardinalidade top-`8u` da margem epistêmica `m_8` |
| `SCAR_CAP_GAIN_MAX_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `4.0f` do ganho adaptativo `cap_gain` |
| `SCAR_CAP_MARGIN_SLOPE_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Inclinação `6.0f` de `1 + 6 * m_8` no ganho adaptativo |
| `SCAR_VAC_WORLD_W_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Peso `0.70f` do suporte de mundo para abstenção `0x00` |
| `SCAR_VAC_BUS_W_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Peso `0.30f` do suporte de barramento para abstenção `0x00` |
| `SCAR_REFLEX_LOSS_WEIGHT_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Peso `0.15f` da perda reflexa `System 1` no treino |
| `SCAR_TSALLIS15_SHIFT_MIN_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso `-16.0f` de shift da bisseção `Tsallis-1.5` em FP32/MSL |
| `SCAR_TSALLIS15_PSUM_EPS_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso `1e-20f` de normalização `p_sum` `Tsallis-1.5` em FP32/MSL |
| `SCAR_TSALLIS15_LO_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Piso `-2.0` FP64 da bisseção shift-invariante `Tsallis-1.5` |
| `SCAR_TSALLIS15_PSUM_EPS_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Piso `1e-24` de normalização `p_sum` `Tsallis-1.5` em FP64 |
| `SCAR_TSALLIS15_TIE_TOL_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Tolerância `1e-7` de detecção de empate máximo `Tsallis-1.5` em FP64 |
| `SCAR_TSALLIS15_LOSS_CAP_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Teto finito `1.0e34` da perda Fenchel–Young `Tsallis-1.5` |
| `scar_core_f2_boundary_step_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Regra única `F2` de fronteira/FIR/carry entre janelas |
| `scar_core_rolled64_src_col` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Rotação intra-bloco-64 de fonte de onda |
| `scar_core_default_head_scalar_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Seed T=0 canônico de `HEAD_SCALARS[0..15]` (Lean vs Titan) |
| `scar_core_world_support_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Suporte geométrico $0.70\,c_w + 0.30\,c_b$ para `cap_gain` / vácuo `0x00` |
| `scar_core_vocab_token_to_nonvac_byte` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Mapeamento canônico de token para byte UTF-8 não-vácuo (`!= 0x00`) |
| `scar_core_is_delimiter_byte` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Classificador ASCII/controle de delimitador de morfema |
| `scar_head_scalar_update_bounds` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Limites `(lo, hi, lr_mult)` de atualização de `HEAD_SCALARS[0..15]` |
| `scar_head_scalar_step_f32` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Passo único sanitizado e clampado de atualização de `HEAD_SCALARS[idx]` (`scar_lean_cpu.c` + `uvv_titan_engine.cu` + testes) |
| `SCAR_EXEC_F2_THETA_MAX_F32` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Teto `1.0f` de `f2_coalesce_theta` compartilhado por `SCARFDv9`, `CUDA` e CLIs |
| `SCAR_EXEC_GATE_THETA_MAX_F32` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Teto `2.0f` de `s1_g0_theta` / `s2_surprise_theta` (`SCARFDv9`, `CUDA`, CLIs) |
| `SCAR_EXEC_VACUUM_KAPPA_ABS_F32` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Limite simétrico `±2.0f` de `vacuum_kappa` (`SCARFDv9`, validadores) |
| `scar_validate_and_clamp_exec_thresholds` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Validador/clamp único de limiares `F2`/`S1`/`S2`/`vacuum_kappa` |
| `scar_vocab_token_to_nonvac_byte` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Projeção segura de token `v` para byte UTF-8 não-vácuo (`!= 0x00`) |
| `scar_is_delimiter_byte` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Predicado único de delimitador de morfema UTF-8 |
| `scar_top8_cap_margin_zmax_f32` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Margem FP64 overflow-safe `m_8` top-1 vs top-8 com saída opcional `zmax` (`scar_math_2e.h` + `scar_qw4_engine_cpu.c`, Wave 2D-3) |
| `scar_top8_cap_margin_f32` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Margem `m_8` top-1 vs top-8 para ganho adaptativo |
| `scar_adaptive_cap_temp_f64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Temperatura adaptativa `T_eff` + derivadas exatas em FP64 |
| `scar_tsallis15_probs_f32` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Projeção `Tsallis-1.5` shift-invariante com fallback uniforme em empate |
| `scar_tsallis15_fenchel_young_loss_f64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Perda canônica Fenchel–Young `Tsallis-1.5` (52 iterações FP64) |
| `scar_causal_byte_at` | `native/include/scar_codec_internal.h` | C11 / C++20 | Lookback causal único sobre janela atual + `recent_bytes[<=64]` |
| `scar_add_rolled64_f32` | `native/include/scar_codec_internal.h` | C11 / C++20 | Acumulação SIMD/C99 de onda rotacionada em bloco-64 |
| `scar_frontend_wave_rep_morpheme_step_f32` | `native/include/scar_codec_internal.h` | C11 / C++20 | Passo único causal `ByteShockFrontEnd` 7-tap + `rep1..3` + morfema (`3×` em CPU/Lean) |
| `scar_encode_world_prompt_f32` | `native/include/scar_codec_internal.h` | C11 / C++20 | Codificação de prompt UTF-8 para vetor unitário `z_world` |
| `scar_recent_bytes_push_u8` | `native/include/scar_operator_core.h` | C11 / C++20 | Atualizador único do anel causal `recent_bytes[SCAR_RECENT_BYTES_CAP]` (`4×` em CPU/Lean/tests) |
| `scar_frontend_reconstruct_hist_tail_f32` | `native/include/scar_operator_core.h` | C11 / C++20 | Reconstrução causal `t = -1` de onda + `rep1..3` (`2×` em CPU/Lean) |
| `scar_dev_rolled64_col` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Rotação intra-bloco-64 de coluna da onda causal em device (`frontend_f2_scouts.cu` + `.cuh`) |
| `scar_dev_fetch_causal_byte` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Leitor causal de byte sobre janela + `recent_bytes[<=64]` em device |
| `ScarDevCausalWindow` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Janela causal extraída (`id0`, 6 lags, `rep1..3`, span de morfema; `2` `.cu`) |
| `scar_core_vacuum_should_abstain_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Regra canônica única de abstenção epistêmica em vácuo `0x00` (`max_world_support < vacuum_kappa`) |
| `scar_adaptive_cap_temp_dteff_dm8_f64` | `native/include/scar_math_2e.h` | C11 / CUDA | Derivada analítica exata `d(T_eff)/d(m_8)` acoplada (incluindo regime saturado `raw_cg > 4`) |
| `scar_top8_clarke_m8_elem_f64` | `native/include/scar_math_2e.h` | C11 / CUDA | Elemento do subgradiente simétrico de Clarke `d(m_8)/d(c_v)` somando `0.0` sob empates arbitrários |
| `scar_validate_exec_thresholds_strict` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Validador estrito fail-closed de limiares de execução (`uvv_titan_engine.cu` + `test_c99_phase0.c`) |
| `scar_core_noble8_qmc_u01_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Quantil determinístico `Noble-8 QMC` 128-bit em `(0, 1)` (zero PRNG/Gaussiana; C99 + CUDA + Metal MSL) |
| `scar_tsallis15_select_qmc_u32` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Seletor pós-Transformer por inversão de CDF `Noble-8 QMC` sobre suporte esparso `Tsallis-1.5` (zero `argmax`; `scar_engine_cpu.c` + `test_c99_phase0.c`) |
| `scar_core_tsallis15_simplex_inv_temp_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Alinhamento de curvatura $1/\sqrt{K}$ no centróide do $K$-simplex `Tsallis-1.5` para roteamento MoE Top-K (`scar_qw4_engine_cpu.c` + `scar_infer_shaders.metal` + testes) |

### Estado 2 — Uso Único (`<= 1` uso direto ou `1` TU local, Alvo de Promoção Definido)
| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `SCAR_F2_FIR_DECAY_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`1×` interno em `scar_core_f2_boundary_step_f32`; promover no 2º uso direto) |
| `SCAR_TSALLIS15_BISECT_ITERS_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`28` iterações; `1×` em `msl_tsallis15_bisect_tau_generic`) |
| `SCAR_TSALLIS15_BISECT_ITERS_F64` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`36` iterações; `1×` em `scar_dev_coop_tsallis15_bisect_fn_f64`) |
| `scar_core_tsallis15_hi_f32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`-2/sqrt(V)`; `1×` em `msl_tsallis15_bisect_tau_generic`) |
| `SCAR_TSALLIS15_LO_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`-2.0f`; `1×` em `msl_tsallis15_bisect_tau_generic`) |
| `SCAR_TSALLIS15_BISECT_ITERS_EVAL` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`52` iterações; `1×` em `scar_tsallis15_fenchel_young_loss_f64`) |
| `scar_core_adaptive_cap_temp_f32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`1×` em `scar_infer_shaders.metal`; promover no 2º uso direto) |
| `scar_head_scalar_default_v9` | `native/include/scar_model_layout.h` | Já em `scar_model_layout.h` (`1×` em `scar_container.c`; promover no 2º construtor v9) |
| `SCAR_SCOUTS_VALUE_SHOCK_W_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`1×` em `scar_core_scouts_world_salience_f32`) |
| `SCAR_SCOUTS_WSAL_MAX_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`1×` em `scar_core_scouts_world_salience_f32`) |
| `SCAR_SCOUTS_SAL_GAIN_SLOPE_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`1×` em `scar_core_scouts_salience_gain_f32`) |
| `scar_score_span_tsallis15_salience` | `native/src/corpus/scar_corpus_ppmi.c` | `native/include/scar_math_2e.h` (se GPU/Metal passar a pontuar saliência de janela) |
| `scar_shard_draw_one_window` | `native/src/corpus/scar_corpus_ppmi.c` | `native/include/scar_codec_internal.h` (se outro sampler de shard surgir) |
| `scar_tsallis15_fy_from_tau_f64` | `native/include/scar_math_2e.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_load_ngram_weights` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_extract_causal_window` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_eval_byte_wave_col` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_REFLEX_TEMP_DEFAULT_F32` | `native/include/scar_math_2e_core.inc` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_core_rolled64_dst_col` | `native/include/scar_math_2e_core.inc` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_EXEC_F2_PATCH_BYTES_MIN` | `native/include/scar_math_2e.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_EXEC_F2_PATCH_BYTES_MAX` | `native/include/scar_math_2e.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_eval_morpheme_span_col` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |

### Estado 3 — Dívida DRY Aberta
- **0 itens.**
