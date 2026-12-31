# Catálogo DRY — Core — `ByteShockFrontEnd`, `F2 CSR`, `Tsallis-1.5` $L_{\text{FY}}$, `Gate G0/S1/S2` & `SC2DSCAR` Core

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `CORE2`** · **`175` Estado 1 + `15` Estado 2 = `190` símbolos (`0` Estado 3)**

### Estado 1 — Canônico Compartilhado (`>= 2` usos ativos)

| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `SCAR_F2_CTRL_BYTE_MAX_U8` | `native/include/core/scar_math_2e_core.inc` | All | Limiar `4u` de byte de controle UTF-8 |
| `SCAR_F2_CTRL_SURPRISE_FLOOR_F32` | `native/include/core/scar_math_2e_core.inc` | All | Piso `0.82f` de surpresa para bytes de controle |
| `SCAR_F2_POOL_DECAY_F32` | `native/include/core/scar_math_2e_core.inc` | All | Decaimento `0.85f` de pooling de pulsos `F2` |
| `SCAR_WAVE_NUM_TAPS` | `native/include/core/scar_math_2e_core.inc` | All | Número de taps causais (`7u`) |
| `SCAR_WAVE_LAGS_INIT` | `native/include/core/scar_math_2e_core.inc` | All | Inicializador `{ 0, 1, 2, 3, 5, 8, 13 }` |
| `SCAR_WAVE_ROLL_STRIDE` | `native/include/core/scar_math_2e_core.inc` | All | Passo `7u` de rotação intra-bloco-64 da onda causal |
| `SCAR_WAVE_REP1_SHIFT` | `native/include/core/scar_math_2e_core.inc` | All | Deslocamento `5u` de harmônica de repetição lag-1 |
| `SCAR_WAVE_REP2_SHIFT` | `native/include/core/scar_math_2e_core.inc` | All | Deslocamento `13u` de harmônica de repetição lag-2 |
| `SCAR_WAVE_REP3_SHIFT` | `native/include/core/scar_math_2e_core.inc` | All | Deslocamento `21u` de harmônica de repetição lag-3 |
| `SCAR_WAVE_REP1_W_F32` | `native/include/core/scar_math_2e_core.inc` | All | Peso `0.42f` de repetição causal lag-1 |
| `SCAR_WAVE_REP2_W_F32` | `native/include/core/scar_math_2e_core.inc` | All | Peso `0.38f` de repetição causal lag-2 |
| `SCAR_WAVE_REP3_W_F32` | `native/include/core/scar_math_2e_core.inc` | All | Peso `0.34f` de repetição causal lag-3 |
| `SCAR_MORPHEME_MAX_SPAN` | `native/include/core/scar_math_2e_core.inc` | All | Janela máxima `12u` de morfema causal |
| `SCAR_MORPHEME_ROLL_STRIDE` | `native/include/core/scar_math_2e_core.inc` | All | Passo `3u` de rotação do acumulador de morfema |
| `SCAR_MORPHEME_DECAY_F32` | `native/include/core/scar_math_2e_core.inc` | All | Decaimento `0.88f` do span de morfema delimitado |
| `SCAR_MORPHEME_MIX_W_F32` | `native/include/core/scar_math_2e_core.inc` | All | Peso `0.28f` de mistura do morfema no polo `world` |
| `SCAR_RECENT_BYTES_CAP` | `native/include/core/scar_math_2e_core.inc` | All | Histórico causal `64u` bytes em `ScarBusStateO1` |
| `SCAR_HS_MIX_FORM` | `native/include/core/scar_math_2e_core.inc` | All | Índice `0u` de `HEAD_SCALARS` (`mix_form`) |
| `SCAR_HS_MIX_WORLD` | `native/include/core/scar_math_2e_core.inc` | All | Índice `1u` de `HEAD_SCALARS` (`mix_world`) |
| `SCAR_HS_MIX_BUS` | `native/include/core/scar_math_2e_core.inc` | All | Índice `2u` de `HEAD_SCALARS` (`mix_bus`) |
| `SCAR_HS_HEAD_TEMP` | `native/include/core/scar_math_2e_core.inc` | All | Índice `3u` de `HEAD_SCALARS` (`head_temp`) |
| `SCAR_HS_CAP_GAIN` | `native/include/core/scar_math_2e_core.inc` | All | Índice `4u` de `HEAD_SCALARS` (`cap_gain`) |
| `SCAR_HS_REFLEX_TEMP` | `native/include/core/scar_math_2e_core.inc` | All | Índice `5u` de `HEAD_SCALARS` (`reflex_temp`) |
| `SCAR_HS_NGRAM_BASE` | `native/include/core/scar_math_2e_core.inc` | All | Base `6u` (`[6..12]`) dos pesos multi-escala de onda |
| `SCAR_HS_TIER_WY` | `native/include/core/scar_math_2e_core.inc` | All | Índice `13u` de `HEAD_SCALARS` (`tier_wy`) |
| `SCAR_HS_TIER_RING` | `native/include/core/scar_math_2e_core.inc` | All | Índice `14u` de `HEAD_SCALARS` (`tier_ring`) |
| `SCAR_HS_TIER_BIORTH` | `native/include/core/scar_math_2e_core.inc` | All | Índice `15u` de `HEAD_SCALARS` (`tier_biorth`) |
| `SCAR_HS_COUNT` | `native/include/core/scar_math_2e_core.inc` | All | Tamanho canônico `16u` de `HEAD_SCALARS` |
| `SCAR_HEAD_HF_RAW_SKIP_W_F32` | `native/include/core/scar_math_2e_core.inc` | All | Peso `0.25f` de skip `hf_raw` no readout `hf_byte` |
| `SCAR_CAP_MARGIN_TOP_K` | `native/include/core/scar_math_2e_core.inc` | All | Cardinalidade top-`8u` da margem epistêmica `m_8` |
| `SCAR_CAP_GAIN_MAX_F32` | `native/include/core/scar_math_2e_core.inc` | All | Teto `4.0f` do ganho adaptativo `cap_gain` |
| `SCAR_CAP_MARGIN_SLOPE_F32` | `native/include/core/scar_math_2e_core.inc` | All | Inclinação `6.0f` de `1 + 6 * m_8` no ganho adaptativo |
| `SCAR_VAC_WORLD_W_F32` | `native/include/core/scar_math_2e_core.inc` | All | Peso `0.70f` do suporte de mundo para abstenção `0x00` |
| `SCAR_VAC_BUS_W_F32` | `native/include/core/scar_math_2e_core.inc` | All | Peso `0.30f` do suporte de barramento para abstenção `0x00` |
| `SCAR_REFLEX_LOSS_WEIGHT_F32` | `native/include/core/scar_math_2e_core.inc` | All | Peso `0.15f` da perda reflexa `System 1` no treino |
| `SCAR_TSALLIS15_SHIFT_MIN_F32` | `native/include/core/scar_math_2e_core.inc` | All | Piso `-16.0f` de shift da bisseção `Tsallis-1.5` em FP32/MSL |
| `SCAR_TSALLIS15_PSUM_EPS_F32` | `native/include/core/scar_math_2e_core.inc` | All | Piso `1e-20f` de normalização `p_sum` `Tsallis-1.5` em FP32/MSL |
| `SCAR_TSALLIS15_LO_F64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Piso `-2.0` FP64 da bisseção shift-invariante `Tsallis-1.5` |
| `SCAR_TSALLIS15_PSUM_EPS_F64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Piso `1e-24` de normalização `p_sum` `Tsallis-1.5` em FP64 |
| `SCAR_TSALLIS15_TIE_TOL_F64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Tolerância `1e-7` de detecção de empate máximo `Tsallis-1.5` em FP64 |
| `SCAR_TSALLIS15_LOSS_CAP_F64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Teto finito `1.0e34` da perda Fenchel–Young `Tsallis-1.5` |
| `scar_core_f2_boundary_step_f32` | `native/include/core/scar_math_2e_core.inc` | All | Regra única `F2` de fronteira/FIR/carry entre janelas |
| `scar_core_rolled64_src_col` | `native/include/core/scar_math_2e_core.inc` | All | Rotação intra-bloco-64 de fonte de onda |
| `scar_core_default_head_scalar_f32` | `native/include/core/scar_math_2e_core.inc` | All | Seed T=0 canônico de `HEAD_SCALARS[0..15]` (Lean vs Titan) |
| `scar_core_world_support_f32` | `native/include/core/scar_math_2e_core.inc` | All | Suporte geométrico $0.70\,c_w + 0.30\,c_b$ para `cap_gain` / vácuo `0x00` |
| `scar_core_vocab_token_to_nonvac_byte` | `native/include/core/scar_math_2e_core.inc` | All | Mapeamento canônico de token para byte UTF-8 não-vácuo (`!= 0x00`) |
| `scar_core_is_delimiter_byte` | `native/include/core/scar_math_2e_core.inc` | All | Classificador ASCII/controle de delimitador de morfema |
| `SCAR_EXEC_F2_THETA_MAX_F32` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Teto `1.0f` de `f2_coalesce_theta` |
| `SCAR_EXEC_GATE_THETA_MAX_F32` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Teto `2.0f` de `s1_g0_theta` / `s2_surprise_theta` (`SCARFD10`) |
| `SCAR_EXEC_VACUUM_KAPPA_ABS_F32` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Limite simétrico `±2.0f` de `vacuum_kappa` (`SCARFD10`, validadores) |
| `scar_vocab_token_to_nonvac_byte` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Projeção segura de token `v` para byte UTF-8 não-vácuo (`!= 0x00`) |
| `scar_is_delimiter_byte` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Predicado único de delimitador de morfema UTF-8 |
| `scar_top8_cap_margin_f32` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Margem FP64 overflow-safe `m_8` top-1 vs top-8 sobre logits raw pré-penalidade |
| `scar_top8_cap_margin_ex_f32` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Extração `m_8` + cópia opcional `out_top8_opt[8]` ordenada decrescentemente para certificado de vácuo `T=1.0` |
| `scar_adaptive_cap_temp_f64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Temperatura adaptativa `T_eff` + derivadas exatas em FP64 |
| `scar_tsallis15_solve_tau_shift_f64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Solver quadrático active-set salvaguardado FP64 (Welford + certificado KKT + bisseção anti-stall) de `tau = lambda* - zmax` `Tsallis-1.5` |
| `scar_tsallis15_probs_f32` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Projeção `Tsallis-1.5` shift-invariante delegando a `scar_tsallis15_solve_tau_shift_f64` |
| `scar_tsallis15_fenchel_young_loss_f64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Perda canônica Fenchel–Young `Tsallis-1.5` delegando a `scar_tsallis15_solve_tau_shift_f64` |
| `scar_causal_byte_at` | `native/include/core/scar_codec_internal.h` | C/C++ | Lookback causal único sobre janela atual + `recent_bytes[<=64]` |
| `scar_add_rolled64_f32` | `native/include/core/scar_codec_internal.h` | C/C++ | Acumulação SIMD/C99 de onda rotacionada em bloco-64 |
| `scar_frontend_wave_rep_morpheme_step_f32` | `native/include/core/scar_codec_internal.h` | C/C++ | Passo único causal `ByteShockFrontEnd` 7-tap + `rep1..3` + morfema |
| `scar_encode_world_prompt_f32` | `native/include/core/scar_codec_internal.h` | C/C++ | Codificação de prompt UTF-8 para vetor unitário `z_world` |
| `scar_recent_bytes_push_u8` | `native/include/core/scar_operator_core.h` | C/C++ | Atualizador único do anel causal `recent_bytes[SCAR_RECENT_BYTES_CAP]` |
| `scar_frontend_reconstruct_hist_tail_f32` | `native/include/core/scar_operator_core.h` | C/C++ | Reconstrução causal `t = -1` de onda + `rep1..3` |
| `scar_core_vacuum_should_abstain_f32` | `native/include/core/scar_math_2e_core.inc` | All | Regra canônica única de abstenção epistêmica em vácuo `0x00` (`max_world_support < vacuum_kappa`) |
| `scar_adaptive_cap_temp_dteff_dm8_f64` | `native/include/core/scar_math_2e.h` | C11 / CUDA | Derivada analítica exata `d(T_eff)/d(m_8)` acoplada (incluindo regime saturado `raw_cg > 4`) |
| `scar_top8_clarke_m8_elem_f64` | `native/include/core/scar_math_2e.h` | C11 / CUDA | Elemento do subgradiente simétrico de Clarke `d(m_8)/d(c_v)` somando `0.0` sob empates arbitrários |
| `scar_core_noble8_qmc_u01_f32` | `native/include/core/scar_math_2e_core.inc` | All | Quantil determinístico `Noble-8 QMC` 128-bit em `(0, 1)` (zero PRNG/Gaussiana) |
| `scar_tsallis15_select_qmc_u32` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Seletor pós-Transformer por inversão de CDF `Noble-8 QMC` sobre suporte esparso `Tsallis-1.5` (zero `argmax`) |
| `scar_core_tsallis15_simplex_inv_temp_f32` | `native/include/core/scar_math_2e_core.inc` | All | Alinhamento de curvatura $1/\sqrt{K}$ no centróide do $K$-simplex `Tsallis-1.5` para roteamento MoE Top-K |
| `SCAR_TSALLIS15_BISECT_ITERS_F32` | `native/include/core/scar_math_2e_core.inc` | `C11/C++20/CUDA/MSL` | Iterações canônicas (`28`) da bisseção `Tsallis-1.5` |
| `scar_core_tsallis15_hi_f32` | `native/include/core/scar_math_2e_core.inc` | `C11/C++20/CUDA/MSL` | Cota superior analítica `-2/sqrt(V)` da bisseção `Tsallis-1.5` |
| `SCAR_TSALLIS15_LO_F32` | `native/include/core/scar_math_2e_core.inc` | `C11/C++20/CUDA/MSL` | Cota inferior analítica `-2.0f` da bisseção `Tsallis-1.5` |
| `SCAR_SCI2D_CODEC_D4_VQ4` | `native/include/core/scar_math_2e_core.inc` | All | Modo canônico `D4 VQ4` em `SC2DSCAR v2/v3` |
| `SCAR_SCI2D_CODEC_GOSSET_E8` | `native/include/core/scar_math_2e_core.inc` | All | Modo canônico `Gosset E8` em `SC2DSCAR v2/v3` |
| `SCAR_SCI2D_G0_SCALE_SENTINEL` | `native/include/core/scar_math_2e_core.inc` | All | Sentinela `-1.0f` de bloco Gate G0 puro (`+0.0f` preserva cicatriz ativa) |
| `SCAR_SCI2D_SUBFLAG_RAW_BYPASS` | `native/include/core/scar_math_2e_core.inc` | All | Subflag `0x0001u` de bypass bruto 0-ULP em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ` | `native/include/core/scar_math_2e_core.inc` | All | Subflag `0x0002u` de equilibração bilateral Ruiz em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_PER_RANK_GAMMA` | `native/include/core/scar_math_2e_core.inc` | All | Subflag `0x0004u` de ganho per-rank ternário em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_POPCNT_ZMASK` | `native/include/core/scar_math_2e_core.inc` | All | Subflag `0x0008u` de máscara POPCNT de zeros exatos em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_NEG_ZERO_MASK` | `native/include/core/scar_math_2e_core.inc` | All | Subflag `0x0010u` de preservação de `-0.0f` em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_ROW_SPIKE_CSR` | `native/include/core/scar_math_2e_core.inc` | All | Subflag `0x0020u` de patches CSR por linha em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_ADAPTIVE_D4` | `native/include/core/scar_math_2e_core.inc` | All | Subflag `0x0040u` de codec adaptativo `D4 VQ4` em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_BIORTH_DUAL` | `native/include/core/scar_math_2e_core.inc` | All | Subflag `0x0080u` de projeção biortogonal dual em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_POPCNT_NANMASK` | `native/include/core/scar_math_2e_core.inc` | All | Subflag `0x0100u` de máscara POPCNT lossless de `NaN`/`sNaN` em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_BLOCK_MEAN_F16` | `native/include/core/scar_math_2e_core.inc` | All | Subflag `0x0200u` de média DC por bloco `fp16` auto-gatilhada em `SC2DSCAR v2` |
| `SCAR_SCI2D_BLKMEAN_Q8_SCALE` | `native/include/core/scar_math_2e_core.inc` | All | Escala Q8 (`256u`) do auto-gate invariante a escala de `BLOCK_MEAN_F16` |
| `SCAR_SCI2D_BLKMEAN_Q8_THR_NUM` | `native/include/core/scar_math_2e_core.inc` | All | Numerador do limiar DC (`3840u`, 15% Q8) do auto-gate `BLOCK_MEAN_F16` |
| `SCAR_SCI2D_BLKMEAN_Q8_THR_DEN` | `native/include/core/scar_math_2e_core.inc` | All | Denominador do limiar DC (`100u`) do auto-gate `BLOCK_MEAN_F16` |
| `scar_core_sci2d_quant_mean_f16_f32` | `native/include/core/scar_math_2e_core.inc` | All | Quantizador finito IEEE-754 `fp16` FP32 da média DC por bloco (`±SCAR_FP16_MAX_F32`, flush ±0/Inf/NaN -> 0) |
| `scar_core_sci2d_blkmean_q8_gate_passes_u64` | `native/include/core/scar_math_2e_core.inc` | All | Predicado 64-bit overflow-proof do auto-gate global Q8 `BLOCK_MEAN_F16` |
| `scar_sci_get_default_d4_lut` | `native/include/core/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Acessor canônico da LUT `D4 VQ4` 256×4 para codecs científicos GPU/CPU |
| `scar_sci_get_default_d4_soa` | `native/include/core/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Acessor canônico da LUT `D4 VQ4` transposta `ScarD4LutSoA` 32B-alinhada |
| `scar_sci_get_default_signs64` | `native/include/core/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Acessor canônico dos 64 sinais científicos `FWHT-64` |
| `scar_sci2d_quant_mean_f16` | `native/include/core/scar_operator_core.h` | C/C++/CUDA | Quantizador `SCAR_HD` FP64 -> `fp16` finito da média DC por bloco (`C99` + `CUDA` device) |
| `scar_sci2d_blkmean_eval_dc_f64` | `native/include/core/scar_operator_core.h` | C/C++/CUDA | Avaliador `SCAR_HD` FP64 de energia DC por bloco (Q8 `[0..256]` + gate `>15%` com guarda `isfinite`; `C99` + `CUDA` device) |
| `scar_sci2d_prep_block64_f32` | `native/include/core/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Preparação unificada Block-64 (centralização DC com gate per-block `>15%` ou tail-padding `mu_valid`) |
| `scar_sci2d_ruiz_equilibrate_elem_f64` | `native/include/core/scar_operator_core.h` | C/C++/CUDA | Equilibrador escalar único Ruiz FP64 + deadband `[0.25, 4.0]` (`C99` + `CUDA` Pass 1 & 2) |
| `scar_sci2d_ruiz_choose_col_first_f64` | `native/include/core/scar_operator_core.h` | C/C++/CUDA | Decisor único de eixo `col_first` Ruiz (`> 1e35` e `col_spread > row_spread`) |
| `scar_sci2d_pack_padded64_from_2d` | `native/include/core/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Empacotador único `2D -> [num_blocks * 64]` delegando a `scar_sci2d_prep_block64_f32` (Gate G0, `mu_valid` tail-padding & `BLOCK_MEAN_F16`; `Metal` + `CUDA` `r > 0`) |
| `scar_sci2d_unpack_padded64_to_2d` | `native/include/core/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Desempacotador único `[num_blocks * 64] -> 2D` + sentinela Gate G0 `-1.0f` (`Metal` + `CUDA` `r > 0`) |
| `ScarSci2DEncBackendOps` | `native/include/core/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Tabela de hooks de backend GPU para encode unificado `SC2DSCAR v2` |
| `scar_sci2d_encode_with_backend` | `native/include/core/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Motor unificado de encode `SC2DSCAR v2` sem duplicação de framing/spikes/CRC32 |
| `ScarNdEncBackendOps` | `native/include/core/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Tabela de hooks de backend GPU para encode 3D `SCARNDv1` |
| `scar_nd_encode_with_backend` | `native/include/core/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Motor unificado de encode 3D `SCARNDv1` sem duplicação de Gram/Jacobi/framing |
| `SCAR_SCI2D_CODEC_INT4_BLK64` | `native/include/core/scar_math_2e_core.inc` | All | Modo canônico `2u` `INT4-B64` simétrico `[-7..+7]` em `SC2DSCAR v2` |
| `SCAR_SCI2D_G0_SCALE_F16_SENTINEL` | `native/include/core/scar_math_2e_core.inc` | All | Sentinela `0xBC00u` (`-1.0f` FP16) de bloco Gate G0 sob `FP16_SCALES` |
| `SCAR_SCI2D_SUBFLAG_FP16_SCALES` | `native/include/core/scar_math_2e_core.inc` | All | Subflag `0x0400u` de escalas de bloco em `FP16` (`SC2DSCAR v2`, incompatível com `BLOCK_MEAN_F16`) |
| `SCAR_SCI2D_SUBFLAG_E8_MULTISHELL` | `native/include/core/scar_math_2e_core.inc` | All | Subflag `0x0800u` de cascas radiais 2-bit `E8-MultiShell` em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_INT4_SCAR` | `native/include/core/scar_math_2e_core.inc` | All | Subflag `0x1000u` de cicatrizes residuais `INT4-B64` (`TA` + `TB` transposto) em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_FWHT_WIDE` | `native/include/core/scar_math_2e_core.inc` | All | Subflag `0x2000u` de rotação `FWHT-512`/`FWHT-1024` pré-quantização em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_COL_SPIKE_FP16` | `native/include/core/scar_math_2e_core.inc` | All | Subflag `0x4000u` de correções esparsas por coluna em `FP16` (`ids` estritamente crescentes) |
| `SCAR_SCI2D_SUBFLAG_SCALE_TILE512` | `native/include/core/scar_math_2e_core.inc` | All | Subflag `0x8000u` de 1 escala `FP16` compartilhada por tile 512-col (`8` Block-64 -> `blk >> 3`, exige `FP16_SCALES` e `cols%512==0`) |
| `scar_core_sci2d_scale_idx` | `native/include/core/scar_math_2e_core.inc` | All | Mapeador canônico de índice de escala por Block-64 (`blk >> 3` sob `SCALE_TILE512`, senão `blk`) |
| `scar_core_sci2d_num_scales_u64` | `native/include/core/scar_math_2e_core.inc` | All | Contagem canônica 64-bit de escalas de bloco (`num_blocks >> 3` sob `SCALE_TILE512`, senão `num_blocks`) |
| `scar_core_sci2d_code_stride` | `native/include/core/scar_math_2e_core.inc` | All | Stride único de bytes de código por Block-64 (`D4=16`, `E8=8`, `INT4=32`, `DUAL/RACE4/JOINT4=16`, `TRIPLE=24`, `E8H/HOLO4/E8H10=12`) |
| `scar_core_int4_blk64_slab_bytes` | `native/include/core/scar_math_2e_core.inc` | All | Tamanho co-localizado de slab `INT4-B64` (`align64(blks*32) + blks*2` escalas `FP16`) |
| `scar_core_sci2d_fwht_wide_width` | `native/include/core/scar_math_2e_core.inc` | All | Resolutor `{512,1024,0}` de largura `FWHT_WIDE` |
| `scar_core_int4_pack_pair_u8` | `native/include/core/scar_math_2e_core.inc` | All | Empacotador simétrico `[-7..+7]` em 1 byte |
| `scar_quantize_block64_direct_f32` | `native/include/core/scar_codec_internal.h` | C/C++ | Quantizador raw-domain `E8`/`E8-MS`/`D4` sem `FWHT-64` interno (`apply_fwht64=0`) para tiles pré-rotacionados `FWHT_WIDE` |
| `scar_core_int4_unpack_nibble_i32` | `native/include/core/scar_math_2e_core.inc` | All | Desempacotador de nibble signed 4-bit simétrico `[-7..+7]` |
| `scar_core_align64_u64` | `native/include/core/scar_math_2e_core.inc` | All | Alinhamento 64B em 64-bit unsigned imune a truncamento 32-bit |
| `scar_core_int4_blk64_scales_off` | `native/include/core/scar_math_2e_core.inc` | All | Offset relativo 64B-alinhado de escalas FP16 em slab `INT4-B64` |
| `scar_core_col_spike_vals_rel_off` | `native/include/core/scar_math_2e_core.inc` | All | Offset relativo 64B-alinhado de valores FP16 em `COL_SPIKE_FP16` |
| `SCAR_SCI2D_IMP_DAMP_MIN_F64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Piso `0.125` de amortecimento Ruiz ponderado por ativação |
| `SCAR_SCI2D_IMP_DAMP_MAX_F64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Teto `8.0` de amortecimento Ruiz ponderado por ativação |
| `SCAR_SCI2D_IMP_MAX_POS_F64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Teto `1.0e12` anti-overflow `log()` em importância de canal |
| `SCAR_SCI2D_IMP_NORM_MIN_F64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Piso `1.0e-6` de importância normalizada por coluna `s_c / exp(mean_log)` |
| `SCAR_SCI2D_IMP_NORM_MAX_F64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Teto `1.0e6` de importância normalizada por coluna `s_c / exp(mean_log)` |
| `SCAR_SCI2D_IMP_DEFAULT_ALPHA_F32` | `native/include/core/scar_math_2e_core.inc` | All | Expoente padrão `0.75f` de importância de canal em `ScarSci2DExtConfig` |
| `SCAR_SCI2D_IMP_ALPHA_MAX_F32` | `native/include/core/scar_math_2e_core.inc` | All | Teto `2.0f` fail-closed de `col_imp_alpha` em `ScarSci2DExtConfig` |
| `SCAR_SCI2D_IMP_MIN_POS_F32` | `native/include/core/scar_math_2e_core.inc` | All | Piso positivo `1.0e-12f` de canal ativo em Ruiz ponderado |
| `SCAR_D4_CANON_INV_SQRT2_F32` | `native/include/core/scar_math_2e_core.inc` | All | Fator canônico `1/sqrt(2)` `0.0-ULP` das cascas `D4 VQ4` |
| `SCAR_D4_CANON_SQRT2_F32` | `native/include/core/scar_math_2e_core.inc` | All | Fator inverso canônico `sqrt(2)` `0.0-ULP` das cascas `D4 VQ4` |
| `scar_core_d4_canon_shell_mul_f32` | `native/include/core/scar_math_2e_core.inc` | All | Multiplicador `0.0-ULP` de casca canônica `D4 VQ4` para LUT `char4` em SRAM |
| `scar_core_d4_canon_inv_shell_mul_f32` | `native/include/core/scar_math_2e_core.inc` | All | Multiplicador inverso `0.0-ULP` de quantização inteira `[-5..+5]` da LUT `D4 VQ4` em SRAM |
| `SCAR_SCI2D_CODEC_TWISTED_DUAL_E8` | `native/include/core/scar_math_2e_core.inc` | All | Modo canônico `3u` `Twisted Dual-E8` (`16 B/blk64` códigos + escala `FP16`, `2.25 bpw`) |
| `SCAR_SCI2D_CODEC_RACE4_TWISTED_E8` | `native/include/core/scar_math_2e_core.inc` | All | Modo canônico `4u` `Race-4×Rot Twisted-E8` (`16 B` códigos + `2 B` `rot_sel_u16` + escala `FP16`, `2.50 bpw`) |
| `SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8` | `native/include/core/scar_math_2e_core.inc` | All | Modo canônico `5u` `Twisted Triple-E8` (`24 B/blk64` códigos + escala `FP16`, `3.25 bpw`) |
| `SCAR_SCI2D_CODEC_JOINT_RACE4_E8` | `native/include/core/scar_math_2e_core.inc` | All | Modo canônico `6u` `Joint-Race4 Twisted-E8` (`16 B` códigos + `2 B` `rot_sel_u16`, pares co-rotacionados `(I,Q0)..(Q2,Q3)` em `4` planos) |
| `SCAR_SCI2D_CODEC_E8H_12B` | `native/include/core/scar_math_2e_core.inc` | All | Modo canônico `7u` `Construction-A E8H-12b` (`12 B/blk64` split-planar `[oi[8],h4_pack[4]]`, `1.531 bpw` c/ `SCALE_TILE512`) |
| `SCAR_SCI2D_CODEC_HOLO4_E8H_14B` | `native/include/core/scar_math_2e_core.inc` | All | Modo canônico `8u` `Holo4-E8H-14b` (`12 B/blk64` + `2 B` `rot_sel_u16`, `4` orientações `{I,Q0..Q2}`, `1.781 bpw` c/ `SCALE_TILE512`) |
| `SCAR_SCI2D_CODEC_E8H_14B_PURE` | `native/include/core/scar_math_2e_core.inc` | All | Modo canônico `9u` `E8H-14b-Pure` (`12 B` + `2 B` `oi_hi2_u16`, `1.019` órbitas $S_8$-isotrópicas `n2<=64`, `FWHT_WIDE` obrigatório, `1.781 bpw` c/ `SCALE_TILE512`) |
| `SCAR_E8H10_MAX_ORBIT` | `native/include/core/scar_math_2e_core.inc` | All | Índice máximo válido `1019u` da tabela `E8H-10b` (`0` vácuo, `1..1019` ativos, `1020..1023` proibidos) |
| `SCAR_E8H10_LUT_LEN` | `native/include/core/scar_math_2e_core.inc` | All | Comprimento `1024u` (`2.048 B`) da tabela canônica `uint16_t` `E8H-10b` (0 B extras em `Qw4LatLutSmem`) |
| `SCAR_TWISTED_E8_RHO1_F32` | `native/include/core/scar_math_2e_core.inc` | All | Fator diádico exato `0.5625f` (`9/16`) do plano residual `Leaf-2` `Twisted-E8` |
| `SCAR_TWISTED_E8_RHO2_F32` | `native/include/core/scar_math_2e_core.inc` | All | Fator diádico exato `0.3125f` (`5/16`) do plano residual `Leaf-3` `Twisted-E8` |
| `SCAR_TWISTED_E8_NUM_ORIENTS` | `native/include/core/scar_math_2e_core.inc` | All | Contagem canônica `4u` de orientações discretas `m ∈ {0..3}` (`RACE4`/`JOINT_RACE4`/`HOLO4_E8H`) |
| `SCAR_TWISTED_E8_MAX_EXTRA_PLANES` | `native/include/core/scar_math_2e_core.inc` | All | Teto canônico `4u` de planos extras não-escalados `Q_pl^T x` (`scar_core_sci2d_twisted_extra_planes` + `SCAR_TWISTED_E8_XROT_TOTAL_PLANES`) |
| `SCAR_TWISTED_E8_XROT_TOTAL_PLANES` | `native/include/core/scar_math_2e_core.inc` | All | Total canônico `5u` (`1 + 4`) de planos `x_rot` (base `FWHT` + até `4` planos não-escalados `Q_pl^T x`) |
| `SCAR_SCI2D_SUBFLAG_GEMV_SUPPORTED_MASK` | `native/include/core/scar_math_2e_core.inc` | All | Máscara `0xFC86u` de subflags suportados por Block-GEMV (validada em `scar_sci2d_build_block_gemv_params` e `scar_scientific_2d.c`) |
| `scar_core_sci2d_is_twisted_e8` | `native/include/core/scar_math_2e_core.inc` | All | Predicado único de pertencimento à família composta `Twisted-E8` (`codec_mode ∈ {3, 4, 5, 6}`, códigos `<= 240`) |
| `scar_core_sci2d_is_e8h` | `native/include/core/scar_math_2e_core.inc` | All | Predicado único de pertencimento à família `Construction-A E8H` 8-bit (`codec_mode ∈ {7, 8}`, `12 B/blk64`) |
| `scar_core_sci2d_is_e8h10` | `native/include/core/scar_math_2e_core.inc` | All | Predicado único de pertencimento à família `Construction-A E8H` 10-bit $S_8$-isotrópica (`codec_mode == 9u`, `FWHT_WIDE` obrigatório) |
| `scar_core_sci2d_has_rot_sel_u16` | `native/include/core/scar_math_2e_core.inc` | All | Predicado único do sidecar `rot_sel_u16` (`codec_mode ∈ {4, 6, 8}`) |
| `scar_core_sci2d_twisted_rot_active` | `native/include/core/scar_math_2e_core.inc` | All | Predicado único de ativação do seletor de rotação Twisted (`RACE4: c2!=0`, `JOINT_RACE4: (c1\|c2)!=0`) |
| `scar_core_sci2d_has_aux_u16` | `native/include/core/scar_math_2e_core.inc` | All | Predicado único de presença do plano auxiliar `uint16` por bloco (`E8-MS` `shells_u16`, `RACE4`/`JOINT_RACE4`/`HOLO4_E8H` `rot_sel_u16` ou `E8H_14B_PURE` `oi_hi2_u16`) |
| `scar_core_sci2d_twisted_extra_planes` | `native/include/core/scar_math_2e_core.inc` | All | Contagem de planos ortogonais não-escalados `Q_pl^T x` (`Dual=1`, `Triple=2`, `Holo4=3`, `Race4/Joint4=4`, `E8H_12B/E8H_14B_PURE=0`) |
| `scar_core_twisted_e8_apply_stage_f32` | `native/include/core/scar_math_2e_core.inc` | All | Estágio ortogonal `Uniform3+SignMask` 2×2 por índice de estágio (`0..2`, mantém apenas 3 escalares vivos por estágio, `-6` GPRs de pico) |
| `scar_core_twisted_e8_butterfly_inplace_f32` | `native/include/core/scar_math_2e_core.inc` | All | Borboleta ortogonal enxuta in-place de 3 estágios $Q_m$/$Q_m^\top$ para octetos finitos limitados (`E8` / `s_tile` / encoder / C99 / Metal / CUDA) |
| `scar_core_twisted_e8_add_plane_f32` | `native/include/core/scar_math_2e_core.inc` | All | Acumulador único in-place de plano residual `Twisted-E8` (`io_w8 += rho * Q_m io_u`, `-8` GPRs) em C99, Metal MSL e CUDA |
| `scar_core_e8h_unpack_h4` | `native/include/core/scar_math_2e_core.inc` | All | Extrator canônico do nibble Hamming `[8,4,4]` (`h4`) de `h4_pack[g>>1]` por paridade de `octad_idx` |
| `scar_core_e8h_hamming84_mask` | `native/include/core/scar_math_2e_core.inc` | All | Gerador algébrico branchless 3-op (`0x6996u` + paridade) de palavras-código `RM(1,3)` Extended Hamming `[8,4,4]` (`0` tabelas) |
| `scar_core_e8h_digit_to_signed_i32` | `native/include/core/scar_math_2e_core.inc` | All | Mapeador canônico de dígito 2-bit `E8H` para coordenada `2*E8` (`0→+1, 1→-3, 2→+5, 3→0` vácuo) |
| `scar_core_e8h_orbit_pack_u16` | `native/include/core/scar_math_2e_core.inc` | All | Switch stateless das 255 órbitas ímpares mínimas `n2<=48` + `0xFFFFu` vácuo (`0` `#ifdef`, `0` `.local`, `0` `-Wunused-const-variable`) |
| `scar_core_e8h_decode_octad_f32` | `native/include/core/scar_math_2e_core.inc` | All | Decodificador canônico `Construction-A E8H` em escala `0.5f` (`RMS ~ 1.0`) com rotação externa opcional `P_m` (`0=I, 1..3=Q_{0..2}`) |
| `scar_get_canonical_e8h_orbits_u16` | `native/include/core/scar_codec_internal.h` | `C11/C++20` | Exportador da tabela canônica de 256 órbitas `E8H` (`libscar_codec` + ponte Python `scar_codec_bridge.py`) |
| `scar_core_e8h10_digit_to_signed_i32` | `native/include/core/scar_math_2e_core.inc` | All | Mapeador canônico de dígito 2-bit `E8H-10b` para coordenada `2*E8` (`0→+1, 1→-3, 2→+5, 3→-7`, vácuo `0xFFFFu` separado) |
| `scar_core_e8h_shell_edge_u32` | `native/include/core/scar_math_2e_core.inc` | All | Fronteiras canônicas das 8 cascas `Construction-A E8H / E8H-10b` (`1,2,10,38,102,228,452,796,1020`; fonte única para `scar_codec_simd.c`, `scar_scientific_2d.c` e testes) |
| `scar_core_e8h10_unpack_oi` | `native/include/core/scar_math_2e_core.inc` | All | Desempacotador único 10-bit `oi = lo8 \| (hi2 << 8)` para `SCAR_SCI2D_CODEC_E8H_14B_PURE` |
| `scar_core_e8h10_decode_pack_octad_f32` | `native/include/core/scar_math_2e_core.inc` | All | Decodificador canônico `E8H / E8H-10b` a partir de `pk` `uint16` em escala `0.5f` (fail-closed `0xFFFFu → 0`) |
| `scar_get_canonical_e8h10_orbits_u16` | `native/include/core/scar_codec_internal.h` | `C11/C++20` | Exportador da tabela canônica de `1.024` entradas `E8H-10b` (`1.019` órbitas $S_8$-isotrópicas, CRC32 `0x9EE80AEFu`) |
| `scar_e8h_rm13_fwht8_f64` | `native/include/core/scar_codec_internal.h` | `C11/C++20` | Borboleta bit-exata `FWHT-8 RM(1,3)` de 24 ops (`PERM={7,4,5,2,6,1,0,3}`, fonte única para `scar_scientific_2d.c` e `Gate 51`) |
| `scar_core_int4_byte_sym_valid` | `native/include/core/scar_math_2e_core.inc` | `C11/C++20/CUDA/MSL` | Validador Law-1 de rejeição do nibble `-8`/`0x8` |
| `scar_core_sci2d_scale_shift` | `native/include/core/scar_math_2e_core.inc` | All | Deslocamento canônico `0u`/`3u` para `SCALE_TILE512` (reutilizado por `scar_core_sci2d_scale_idx`, `scar_core_sci2d_num_scales_u64` e os 4 kernels rápidos `B=1` Metal) |

### Estado 2 — Uso Único em Header/Shader Compartilhado (`<= 1` consumidor ativo)

| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `SCAR_F2_FIR_DECAY_F32` | `native/include/core/scar_math_2e_core.inc` | `1×` interno em `scar_core_f2_boundary_step_f32`; promover no 2º uso direto |
| `SCAR_TSALLIS15_BISECT_ITERS_F64` | `native/include/core/scar_math_2e_core.inc` | `36` iterações; `1×` em `scar_dev_coop_tsallis15_bisect_fn_f64` |
| `SCAR_TSALLIS15_BISECT_ITERS_EVAL` | `native/include/core/scar_math_2e_core.inc` | `52` iterações máx.; `1×` em `scar_tsallis15_solve_tau_shift_f64` |
| `scar_core_adaptive_cap_temp_f32` | `native/include/core/scar_math_2e_core.inc` | `1×` em `scar_titan_shaders.metal`; promover no 2º uso direto |
| `SCAR_SCOUTS_VALUE_SHOCK_W_F32` | `native/include/core/scar_math_2e_core.inc` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_SCOUTS_WSAL_MAX_F32` | `native/include/core/scar_math_2e_core.inc` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_SCOUTS_SAL_GAIN_SLOPE_F32` | `native/include/core/scar_math_2e_core.inc` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_tsallis15_fy_from_tau_f64` | `native/include/core/scar_math_2e.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_REFLEX_TEMP_DEFAULT_F32` | `native/include/core/scar_math_2e_core.inc` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_core_rolled64_dst_col` | `native/include/core/scar_math_2e_core.inc` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_EXEC_F2_PATCH_BYTES_MIN` | `native/include/core/scar_math_2e.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_EXEC_F2_PATCH_BYTES_MAX` | `native/include/core/scar_math_2e.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_SCI2D_SUBFLAG_KNOWN_MASK` | `native/include/core/scar_math_2e_core.inc` | Máscara `0xFFFFu` de validação `SC2DSCAR v2`; `scar_scientific_2d.c` |
| `SCAR_SCI2D_SUBFLAG_LEGACY_MASK` | `native/include/core/scar_math_2e_core.inc` | Máscara `0x03FFu` de subflags legados para guarda fail-closed GPU; `scar_scientific_codec.h` |
| `scar_core_sci2d_blkmean_eval_dc_f32` | `native/include/core/scar_math_2e_core.inc` | Avaliador FP32 de energia DC por bloco + Q8 `[0..256]`; `1×` em `scar_codec_shaders.metal` |

### Estado 3 — Dívida DRY Aberta

- **0 itens.**
