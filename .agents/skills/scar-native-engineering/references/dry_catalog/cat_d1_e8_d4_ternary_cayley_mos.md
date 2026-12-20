# Categoria D1 — `Gosset E8`, `D4 VQ4`, `FWHT-64`, Ternário $C^1$ `2-bit`, `UVV(8,16)`, `Cayley`, `MoS` & `PointScarFlow 3D`

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `D1`** · **`219` Estado 1 + `37` Estado 2 = `256` símbolos (`0` Estado 3)**

## Categoria D1 — `Gosset E8`, `D4 VQ4`, `FWHT-64`, Ternário $C^1$ `2-bit`, `UVV(8,16)`, `Cayley`, `MoS` & `PointScarFlow 3D`

### Estado 1 — Canônico Compartilhado (Reuso Obrigatório, Zero Bypass)
| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `SCAR_FWHT64_NORM_SCALE` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Escala ortogonal `0.125f` (`1/8`) da `FWHT-64` |
| `SCAR_FWHT64_PRESCALE_DOWN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Pré-escala exata `0.015625f` (`2^-6`) anti-overflow da `FWHT-64` |
| `SCAR_FWHT64_PRESCALE_UP` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Pós-escala exata `8.0f` (`2^+3`) da `FWHT-64` |
| `SCAR_FWHT64_PRESCALE_THRESH_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limiar `5.31691198e36f` de ativação de pré-escala da `FWHT-64` |
| `SCAR_FWHT64_CLAMP_PRE8_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `4.25352958651173079329e37f` (`FLT_MAX/8`) pré-unscale da `FWHT-64` |
| `SCAR_CAYLEY_R_TILE_MAX` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Largura de tile `24` de Schur `2x2` + Strang palindrômico (`r_tot <= 24` exato indiviso) |
| `SCAR_CAYLEY_R_TILE_TRI` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Tamanho triangular simétrico `R*(R+1)/2 = 300` para blocos `s_vtv`/`s_utu` compactados em `Cayley` |
| `SCAR_CAYLEY_SCHUR_PIV_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Pivô mínimo `1e-7f` Schur `2x2` em FP32/MSL |
| `SCAR_CAYLEY_SCHUR_MAX_SCALE_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limiar rigidez `1.0e2f` FP32 Schur/Apply (`2×`: Metal MSL + CUDA `cayley_mos_grouped.cu`) |
| `SCAR_CAYLEY_GJ_PIV_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Pivô mínimo `1e-12f` Gauss–Jordan `2r x 2r` em FP32/MSL |
| `SCAR_CAYLEY_UV_CLAMP_ABS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Clamp `1.0e8f` de geradores `U/V` de `Cayley–Woodbury` |
| `SCAR_BLOCK_CAYLEY_DT_MIX` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Passo `0.20f` do mixer harmônico `BlockCayley` |
| `SCAR_CAYLEY_FLOW_DT` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Passo `0.35f` do fluxo simplético de `Cayley–Woodbury` |
| `SCAR_CAYLEY_CYCLE_TAU_STRIDE` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Passo `0.25f` de fase de ciclo para `encode_tau4` |
| `SCAR_MOS_MAX_TOPK` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto canônico `4u` de especialistas ativos `MoS` |
| `SCAR_MOS_GAMMA_READ_MAX` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `64.0f` de leitura segura de `gamma` do `MoS` |
| `SCAR_MOS_KAPPA_CLAMP_LO` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso `-1.0f` de leitura segura de horizonte `kappa` do `MoS` |
| `SCAR_MOS_KAPPA_DORMANT_CEIL` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `1.05f` de leitura segura de `kappa` dormente do `MoS` |
| `SCAR_P3D_NUM_ANCHORS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Número canônico `16u` de polos/âncoras de `PointScarFlow 3D` |
| `SCAR_P3D_HARMONIC_BANDS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Número canônico `15u` de bandas harmônicas 4D (`60` canais + `tau4`) |
| `SCAR_CS_PRESCALE_AMAX_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limiar `1.0e6f` de pré-escala `2^E` nos codificadores Conway–Sloane `E8` e `E8-MultiShell` |
| `SCAR_E8_MS_NUM_SHELLS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Número canônico `4u` de cascas radiais não-nulas diádicas 0-ULP de `Gosset E8-MultiShell` |
| `SCAR_E8_MS_SHELL0_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Casca radial 0-ULP `0.50f` (`1/2`) de `Gosset E8-MultiShell` |
| `SCAR_E8_MS_SHELL1_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Casca radial 0-ULP `0.8125f` (`13/16`) de `Gosset E8-MultiShell` |
| `SCAR_E8_MS_SHELL2_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Casca radial 0-ULP `1.125f` (`9/8`) de `Gosset E8-MultiShell` |
| `SCAR_E8_MS_SHELL3_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Casca radial 0-ULP `1.625f` (`13/8`) de `Gosset E8-MultiShell` |
| `SCAR_E8_MS_LM_SHELL0_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Casca `M_LM` `0.5625f` (`9/16`) `E8-MS` |
| `SCAR_E8_MS_LM_SHELL1_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Casca `M_LM` `0.8125f` (`13/16`) `E8-MS` |
| `SCAR_E8_MS_LM_SHELL2_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Casca `M_LM` `1.0625f` (`17/16`) `E8-MS` |
| `SCAR_E8_MS_LM_SHELL3_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Casca `M_LM` `1.4375f` (`23/16`) `E8-MS` |
| `SCAR_E8_MS_PACK_SHELL1_U16` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Palavra empacotada `0x5555u` (8× Shell-1 `0.8125f` por Block-64 `SCARFD10`) |
| `SCAR_E8_MS_L8_DITHER_MAX_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `0.08f` (`< 0.15625f`) de dither QMC no estágio L8 para zero thrashing radial |
| `SCAR_E8_MS_RADIAL_RMS_CEIL` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto radial `1.80` acima da casca externa `1.625` (salvaguarda compressiva `SCARFD10`) |
| `scar_core_e8_ms_shell_mul_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Lookup 0-ULP do multiplicador radial diádico 2-bit de `Gosset E8-MultiShell` (`C99/CUDA/MSL`) |
| `scar_core_e8_ms_pack_blk64` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Empacotador 8×2-bit (`uint16_t`) das cascas `E8-MultiShell` por Block-64 (`C99/CUDA/MSL`) |
| `scar_core_e8_ms_unpack_octad` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Desempacotador 2-bit por octade `[0..7]` das cascas `E8-MultiShell` (`C99/CUDA/MSL`) |
| `scar_core_conway_sloane_prepare_vec8` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Preâmbulo único sanitize + pré-escala `2^E` FTZ-immune dos codificadores `E8` e `E8-MultiShell` |
| `scar_core_conway_sloane_best240_vec8` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Maximizador direcional $\mathcal{O}(8)$ sobre as 240 raízes mínimas `E8` compartilhado por 1-casca e `E8-MultiShell` |
| `scar_core_conway_sloane_best240_fast_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Maximizador FP32 $\mathcal{O}(8)$ 240 raízes `E8` com detector de empate |
| `scar_core_conway_sloane_encode_vec8_ms_ex` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Codificador $\mathcal{O}(8)$ `E8-MS` FP64 (`M_canon`/`M_LM`) |
| `scar_core_conway_sloane_encode_vec8_ms` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Codificador $\mathcal{O}(8)$ `Gosset E8-MultiShell` 0-ULP (240/240 cones, 5 cascas) |
| `scar_core_conway_sloane_encode_vec8_ms_fast_f32_ex` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Codificador rápido FP32 $\mathcal{O}(8)$ `E8-MS` com fallback FP64 em extremos/empates |
| `SCAR_QUANT_SCALE_MIN_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso `1e-35f` de escala válida no quantizador Block-64 (`C99/CUDA/MSL`) |
| `SCAR_QUANT_PRESCALE_LO_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limiar inferior `1e-28f` de pré-escala `2^E` no quantizador Block-64 |
| `SCAR_QUANT_PRESCALE_HI_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limiar superior `1e28f` de pré-escala `2^E` no quantizador Block-64 |
| `SCAR_QUANT_D4_AMAX_F64_THRESH_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limiar superior `256.0f` de guarda anti-overflow FP64/2^E na busca `D4 VQ4` |
| `SCAR_QUANT_D4_AMIN_F64_THRESH_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limiar inferior `1e-12f` de guarda anti-underflow/FTZ FP64/2^E na busca `D4 VQ4` |
| `SCAR_QUANT_D4_PEAK_DIV_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Divisor de pico `2.15f` para candidatos/escala `D4 VQ4` (`2×` em `scar_core_quant_{build_cands3,init_scale_f32}`) |
| `SCAR_QUANT_D4_RMS_GAIN_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Ganho RMS `1.10f` para candidatos/escala `D4 VQ4` (`3×`: `scar_core_quant_{build_cands3,init_scale_f32}` + `scar_scientific_2d.c`) |
| `SCAR_QUANT_D4_MAXZ_DIV_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Divisor `3.67695526f` de pico máximo para `D4 VQ4` (`2×` em `scar_core_quant_{build_cands3,init_scale_f32}`) |
| `scar_core_conway_sloane_encode_vec8` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Decodificador $O(8)$ Conway–Sloane `Gosset E8` fonte única (`C99/CUDA/MSL`) |
| `scar_core_conway_sloane_encode_vec8_fast_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Codificador rápido FP32 $O(8)$ Conway–Sloane `Gosset E8` com fallback automático exato FP64 em extremos/empates (`C99/CUDA/MSL`) |
| `scar_core_quant_safe_inv_scale_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Inversa segura de escala candidata `> 1e-35f` no quantizador Block-64 (`C99/CUDA/MSL`) |
| `scar_core_quant_build_cands3` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Gerador único dos 3 candidatos variacionais `E8`/`D4` do quantizador Block-64 (`C99/CUDA/MSL`) |
| `scar_core_quant_init_scale_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Seletor único de escala inicial `E8`/`D4` do quantizador Block-64 (`C99/CUDA/MSL`) |
| `SCAR_P3D_CAP_TEMP` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Temperatura `6.0f` da calota `Tsallis-1.5` de `PointScarFlow 3D` |
| `SCAR_P3D_ANCHOR_CAP_W` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Peso `0.50f` do centroide de calota âncora em `PointScarFlow 3D` |
| `SCAR_P3D_OT_ANCHOR_W` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Peso `0.65f` da âncora OT em `PointScarFlow 3D` |
| `SCAR_P3D_OT_CENTROID_W` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Peso `0.35f` do centroide OT em `PointScarFlow 3D` |
| `SCAR_P3D_VEL_OT_W` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Peso `0.75f` da velocidade OT em `PointScarFlow 3D` |
| `SCAR_P3D_VEL_E8_W` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Peso `0.25f` da velocidade residual `E8` em `PointScarFlow 3D` |
| `SCAR_P3D_E8_OUT_CHUNKS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Número de chunks `21` de saída 3D de `POINT3D_VEL_E8` |
| `SCAR_P3D_PT_TRIG_CLAMP` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Clamp trigonométrico seguro de `PointScarFlow 3D` / `encode_tau4` |
| `SCAR_P3D_GOLDEN_RATIO_INV` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Inverso da razão áurea `0.6180339887498949f` da esfera de Fibonacci $S^2$ |
| `SCAR_P3D_TWO_PI_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Constante `2*pi` em FP32 para esfera de Fibonacci $S^2$ |
| `scar_core_model_qkv_rows` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Linhas de saída de `BUS_QKV_E8`: `align64(2*dk + db + G)` (C/C++/CUDA/MSL) |
| `scar_core_op_is_active` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Predicado canônico de operador `E8+Ternário` ativo |
| `scar_core_ternary_row_bytes` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Largura empacotada overflow-safe `ceil(cols / 4)` |
| `scar_core_unpack_ternary_elem` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Desempacotador branchless 2-bit (`0b01 -> +1`, `0b10 -> -1`, demais -> `0`) |
| `scar_core_encode_tau4` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Codificação harmônica 4D de fase $\tau$ de ciclo (clampada para trig seguro) |
| `scar_core_safe_inv_det_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Inversa segura de `det` (`1.0f` fallback em singular/`NaN`) |
| `scar_core_mos_effective_gate` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Gate efetivo `MoS` com rejeição fail-closed de `NaN`/`±Inf` e clamp `[0, 64]` |
| `scar_core_p3d_fibonacci_s2_point` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Ponto determinístico da esfera de Fibonacci $S^2$ |
| `scar_core_p3d_target_crystal_dir` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Direção alvo canônica dos 16 polos 3D |
| `scar_core_p3d_harmonic_band4` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Banda harmônica 4D clampada para `PointScarFlow 3D` |
| `scar_core_p3d_harmonic_embed64` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Embedding harmônico 64D clampado para `PointScarFlow 3D` |
| `SCAR_C1_TAU_E8_SCAR` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Limiar $C^1$ `0.50f` de cicatrizes ternárias em operadores `E8` |
| `SCAR_C1_TAU_MOS_SCAR` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Limiar $C^1$ `0.35f` de cicatrizes ternárias em especialistas `MoS` |
| `SCAR_C1_PSI_PRIME_FLOOR` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Piso da derivada analítica racional $C^1$ ternária |
| `SCAR_TERNARY_THRESH_RMS_COEFF` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Coeficiente `0.68f * rms` de quantização ternária `2-bit` |
| `SCAR_TERNARY_GAP_MIN_RMS_COEFF` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Piso de gap mínimo proporcional ao RMS para flip ternário |
| `SCAR_CAYLEY_SCHUR_PIV_A_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Pivô mínimo `1e-8` do bloco `A` na fatoração Schur `2x2` FP64 |
| `SCAR_CAYLEY_SCHUR_PIV_S_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Pivô mínimo `1e-12` do complemento de Schur `S` FP64 |
| `SCAR_CAYLEY_GJ_PIV_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Pivô mínimo `1e-15` no fallback Gauss–Jordan `2r x 2r` FP64 |
| `SCAR_BLOCK_CAYLEY_DET_EPS_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Piso `1e-15` de determinante do `BlockCayley` em FP64 |
| `scar_op_is_active` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Predicado único de operador `E8+Ternário` ativo |
| `scar_ternary_row_bytes` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Largura empacotada `(cols + 3u) >> 2` (2-bit/elem) |
| `scar_ternary_tail_mask` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Máscara de bits válidos no último byte de linha ternária |
| `scar_quantize_ternary_elem` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Quantizador escalar simétrico `{-1, 0, +1}` por limiar |
| `scar_rational_c1_ternary_psi` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Função racional $C^1$ ternária (Zero-STE) |
| `scar_rational_c1_ternary_psi_prime` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Derivada analítica $C^1$ ternária (Zero-STE) |
| `scar_build_canonical_e8_lut256` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | LUT canônica `Gosset E8` (`RMS = 1.000` + `0x00` + `H_8`) |
| `scar_fwht64_inplace` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Transformada `FWHT-64` ortogonal in-place |
| `SCAR_MAX_MACRO_CYCLES` | `native/include/scar_api.h` | C11 / C++20 / CUDA | Teto `2038u` garantindo `layer_id` sem wrap `uint16_t` |
| `SCAR_P3D_MAX_WS_BYTES` | `native/include/scar_model_layout.h` | C11 / C++20 / ObjC++ | Teto canônico `4 MiB` do workspace disjunto de `PointScarFlow 3D` |
| `SCAR_MAX_MOS_EXPERTS` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Teto `65535u` de especialistas `MoS` por macro-ciclo |
| `SCAR_MAX_DIM_ALIGN64` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Teto `65472u` de dimensão alinhada a 64 em `uint16_t` |
| `SCAR_UVV_Q4_LO` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Piso `-8` de quantização Vernier 4-bit `UVV` |
| `SCAR_UVV_Q4_HI` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Teto `+7` de quantização Vernier 4-bit `UVV` |
| `SCAR_UVV_Q8_LO` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Piso `-128` de quantização Vernier 8-bit `UVV` |
| `SCAR_UVV_Q8_HI_HOMOTHETIC` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Teto `+112` homotético `16:1` de Vernier 8-bit `UVV` |
| `SCAR_UVV_Q8_HI_FULL` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Teto `+127` int8 cheio para momento/fold `UVV` e `Scar Lean` |
| `SCAR_INIT_TAU_TRI_COMPASS` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Semente `0.55f` de `tau_base` para `TRI_COMPASS_E8` |
| `SCAR_INIT_TAU_POINT3D_VEL` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Semente `0.45f` de `tau_base` para `POINT3D_VEL_E8` |
| `SCAR_INIT_TAU_FLOW_COLLINEAR` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Semente `0.12f` de `tau_base` para novos ciclos colineares na expansão isométrica |
| `SCAR_INIT_TAU_MIX` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Semente `0.40f` de `tau_base` para mixers harmônicos `MIX_{W,F}_E8` |
| `SCAR_MOS_SEED_T0_KAPPA` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Horizonte `0.12f` de semente `T=0` de especialistas `MoS` |
| `SCAR_MOS_SEED_T0_GAMMA` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Ganho `0.25f` de semente `T=0` de especialistas `MoS` |
| `SCAR_MOS_EXPAND_DORMANT_KAPPA` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Horizonte `1.01f` dormente Zero-Shock na expansão isométrica `MoS` |
| `scar_mos_scaled_kappa_f32` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Horizonte `kappa` escalado por $0.50 / \sqrt{d_{\text{cond}}}$ evitando zona morta `4.7σ` no `MoS` |
| `SCAR_MOS_KG_KAPPA_UPD_LO` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Piso `-0.10f` de atualização de `kappa` no `MoS` |
| `SCAR_MOS_KG_KAPPA_UPD_HI` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Teto `0.85f` de atualização de `kappa` no `MoS` |
| `SCAR_MOS_KG_GAMMA_UPD_LO` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Piso `0.02f` de atualização de `gamma` no `MoS` |
| `SCAR_MOS_KG_GAMMA_UPD_HI` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Teto `2.50f` de atualização de `gamma` no `MoS` |
| `SCAR_MOS_KG_GRAD_CLAMP` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Clamp `2.0f` de gradiente de `kappa`/`gamma` no `MoS` |
| `SCAR_MOS_KG_KAPPA_LR_MULT` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Multiplicador `0.15f` de LR para `kappa` do `MoS` |
| `SCAR_MOS_KG_GAMMA_LR_MULT` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Multiplicador `0.25f` de LR para `gamma` do `MoS` |
| `SCAR_MOS_EXPAND_FALLBACK_GAMMA` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Ganho fallback de expansão isométrica de especialistas `MoS` |
| `SCAR_MOS_WAKE_GAMMA_THRESH` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Limiar de despertar de especialista dormente `MoS` |
| `SCAR_TAU_ZERO_DEADZONE` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Zona morta de `tau_base` próximo a zero |
| `SCAR_GAMMA_UPDATE_ABS_MAX` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Teto absoluto de passo de atualização de `gamma_scar` |
| `SCAR_TAU_SHELL_ABS_MAX` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Teto absoluto de casca `tau_base` |
| `SCAR_TAU_SADDLE_PROBE_EPS` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Perturbação determinística anti-sela de `tau_base` |
| `scar_pack_ternary4` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Empacotamento 4×2-bit `{-1, 0, +1}` em 1 byte |
| `scar_unpack_ternary_elem` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Leitor 2-bit por índice de elemento em linha ternária |
| `scar_encode_tau4` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Codificação harmônica 4D de fase $\tau$ em C/C++/CUDA |
| `scar_build_harmonic_unit_frame_f32` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Quadros harmônicos determinísticos unitários (Zero-Gaussiana) |
| `scar_cayley_woodbury_schur_strang_step_f32` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Passo simplético `Cayley–Woodbury` posto irrestrito (Schur `2x2` + Strang) |
| `scar_model_align64_dim` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Alinhamento de dimensões `[64, 65472]` múltiplo de 64 (imune a `UINT32_MAX` wrap) |
| `scar_model_default_d_key` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Dimensão associativa padrão `d_key` 64-alinhada a partir de `d_model` (`4×` em C99/tests) |
| `scar_model_qkv_rows` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Linhas de saída de `BUS_QKV_E8`: `align64(2*dk + db + G)` |
| `scar_model_flow_cond_cols` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Colunas de condicionamento de fluxo: `align64(d_partner + db + 4)` |
| `scar_default_ckpt_every` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Cadência Lei 10 de checkpoint/auto-grow (`>= 10` passos) |
| `scar_op_e8_bytes` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Contrato de tamanho em bytes de matriz `E8` (`rows * (cols>>3)`) |
| `scar_op_e8_shells_bytes` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Tamanho em bytes da Seção 1 (`shells_u16`, `rows * (cols>>6) * 2`) do slab `SCARFD10` |
| `scar_op_e8_shells_offset` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Deslocamento 64B-alinhado da Seção 1 (`shells_u16`) dentro do slab `SCARFD10` |
| `scar_op_e8_ms_slab_bytes` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Tamanho total do slab colocalizado de 2 seções `SCARFD10` (`1.250 bpw`) |
| `scar_e8_ms_validate_codes_le240` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Validador Law-1 de Seção 0 (`codes_u8[k] <= 240u`) em `SCARFD10` (`scar_operator_core.c` + `scar_container.c`) |
| `scar_simd_e8_ms_ternary_gemm_f32` | `native/include/scar_api.h` | C11 / C++20 | GEMM SIMD NEON/AVX2/Scalar `Gosset E8-MultiShell + 2-bit Ternary` (`SCARFD10`, `shells_u16` opcional) |
| `scar_op_ta_bytes` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Contrato de tamanho em bytes de `TA` (`rank * row_bytes(cols)`) |
| `scar_op_tb_bytes` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Contrato de tamanho em bytes de `TB` (`rows * row_bytes(rank)`) |
| `scar_op_xa_scratch_per_row_floats` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Stride de `xa_scratch` reservando `+2` slots `(d_row_exp, d_row_flags + d_any_ext)` |
| `scar_op_uvv_vor_bytes` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Tamanho de buffer `UVV` Vernier (`8-bit` vs `4-bit` vs `0`) |
| `scar_op_uvv_mom_bytes` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Tamanho de buffer de momento `UVV` |
| `scar_ternary_matrix_validate_2bit` | `native/include/scar_operator_core.h` | C11 / C++20 | Validador estrito de `0b11` e máscara de cauda |
| `scar_mos_append_factors_f32` | `native/include/scar_operator_core.h` | C11 / C++20 | Roteador `MoS` Top-K + desempacotamento 2-bit único (CPU + Lean, acumulação FP64) |
| `scar_fit_2d_bilateral_scratch_bytes` | `native/include/scar_operator_core.h` | C11 / C++20 | Orçamento de arena scratch para fatoração bilateral 2D (`SC2DSCAR v2/v3`) |
| `scar_fit_2d_bilateral_scar_f32_with_arena` | `native/include/scar_operator_core.h` | C11 / C++20 | Fatorador 2D bilateral Ruiz FP64 zero-malloc em arena (`SC2DSCAR v3`) |
| `scar_eval_2d_ternary_scar_slice_ranks_f32` | `native/include/scar_operator_core.h` | C11 / C++20 | Avaliador SIMD de fatia 2D ternária per-rank (`SC2DSCAR v2/v3`) |
| `scar_extract_2d_deflated_ternary_ranks_f32` | `native/include/scar_operator_core.h` | C11 / C++20 | Fatorador transacional ALS/ICM 2D per-rank ternário (`NAT-01`) |
| `scar_model_count_e8_blocks` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Contador único de blocos `E8` (Lean vs Titan, `Auto-Grow`) |
| `scar_point3d_ot_e8_step_f32` | `native/include/scar_operator_core.h` | C11 / C++20 | Passo único de transporte ótimo `OT + E8` em `PointScarFlow 3D` (CPU + Lean) |
| `scar_quantize_block64_custom_f32` | `native/include/scar_codec_internal.h` | C11 / C++20 | Quantizador Block-64 único (`Gosset E8` / `D4 VQ4` / `CHG-05`) |
| `ScarD4LutSoA` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | LUT `D4 VQ4` transposta `SoA` 32B-alinhada para busca SIMD 8-wide |
| `scar_pack_d4_lut_soa` | `native/include/scar_codec_internal.h` | C11 / C++20 | Empacotador único de LUT `D4 VQ4` + `half_n2` + `max_lut_abs` + `min_nz_lut_abs` em `ScarD4LutSoA` |
| `scar_encode_d4_vec4_soa` | `native/include/scar_codec_internal.h` | C11 / C++20 | Busca `D4 VQ4` SIMD 8-wide NEON/AVX2 com tie-break exato e guarda FP64 |
| `scar_quantize_block64_custom_soa_f32` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Quantizador Block-64 rápido sobre `ScarD4LutSoA` pré-empacotada |
| `scar_conway_sloane_encode_vec8_fast` | `native/include/scar_codec_internal.h` | C11 / C++20 | Decodificador rápido Conway–Sloane para `Gosset E8` |
| `scar_conway_sloane_encode_vec8_ms_fast` | `native/include/scar_codec_internal.h` | C11 / C++20 | Decodificador rápido `Gosset E8-MultiShell` 0-ULP (240/240 cones + 2-bit radial) |
| `scar_quantize_block64_e8_ms_f32` | `native/include/scar_codec_internal.h` | C11 / C++20 | Quantizador Block-64 `Gosset E8-MultiShell` 0-ULP (`1.25 bpp`) com torneio variacional e refit dual-LS |
| `scar_e8_ms_blocks_gather_bounded_f32` | `native/include/scar_codec_internal.h` | C11 / C++20 | Gather SIMD limitado Block-64 `Gosset E8-MultiShell` com `zero_masks` e guarda `±FLT_MAX` |
| `scar_get_canonical_signs64` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Tabela única read-only de 64 sinais Rademacher-0 para `FWHT-64` |
| `SCAR_MUON_DEFAULT_MOMENTUM` | `native/src/cuda/scar_cuda_common.cuh` | CUDA C++20 | Momento padrão `0.90f` do otimizador `Riemannian Muon` |
| `SCAR_MUON_NS_DEFAULT_STEPS` | `native/src/cuda/scar_cuda_common.cuh` | CUDA C++20 | Passos padrão `5` de ortogonalização Newton–Schulz do `Muon` |
| `SCAR_UVV_GRAD_PRESCALE_AMAX_F32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA C++20 | Limiar `1.0e8f` de pré-escalonamento `2^E` de gradientes extremos (`Muon` + `UVV reconstruct`) |
| `SCAR_VORONOI_DELTA_4BIT` | `native/src/cuda/scar_cuda_common.cuh` | CUDA C++20 | Passo diádico `0.125f` (`2^-3`, `< 0.15625f` zero ping-pong em `E8-MultiShell`) de Vernier 4-bit `UVV` |
| `SCAR_VORONOI_DELTA_8BIT` | `native/src/cuda/scar_cuda_common.cuh` | CUDA C++20 | Passo diádico `0.0078125f` (`2^-7`, aninhamento exato `16:1`, 0.0-ULP FP16) de Vernier 8-bit `UVV` |
| `SCAR_DEKKER_FP16_INV_SCALE` | `native/src/cuda/scar_cuda_common.cuh` | CUDA C++20 | Fator inverso `1/2048` (`2^-11`) do split 2-slice `Dekker-WMMA` FP16 |
| `SCAR_E8_SUBUNIT_NORM_SQ_THRESH` | `native/src/cuda/scar_cuda_common.cuh` | CUDA C++20 | Limiar `0.98` da guarda anti-explosão `was_subunit` em `SCARFD10` (evita explosão radial em linhas despertando) |
| `SCAR_MAX_STREAM_WORKSPACE_BYTES` | `native/src/cuda/scar_cuda_common.cuh` | CUDA C++20 | Teto `< 4.5 MiB` do workspace de tiles streaming `E8` |
| `SCAR_FAST_SCAR_AP_SEED` | `native/src/cuda/scar_cuda_common.cuh` | CUDA C++20 | Seed determinística `0xA9F16000ULL` para `ap_f16` fast-scar `UVV` |
| `scar_unpack_s4_nibble` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Desempacotador de nibble com sinal 4-bit `UVV` |
| `scar_pack_s4_pair` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Empacotador de par 4-bit `UVV` em `uint8_t` |
| `ScarStreamingE8Accum` | `native/src/cuda/scar_cuda_common.cuh` | CUDA Host | Acumulador de tiles streaming `E8` + `ATLS` (`< 4.5 MiB`) |
| `ScarCudaUscarMirror` | `native/src/cuda/scar_cuda_common.cuh` | CUDA Host | Espelho VRAM Zero-Sync de cartuchos `.uscar v2` (`RRR`) |
| `scar_uvv_vernier_bounds` | `native/src/cuda/scar_cuda_common.cuh` | CUDA C++20 | Envelope homotético `16:1` (`[-128, +112]` / `[-8, +7]`) |
| `scar_uvv_mom_bounds` | `native/src/cuda/scar_cuda_common.cuh` | CUDA C++20 | Limites simétricos de momento INT4/INT8 `UVV` (`[-8, +7]` / `[-127, +127]`; `4×` em `e8_substrate.cu`) |
| `scar_dev_ternary_inv_sigma_f32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Denominador inverso RMS `1/max(0.68*dim^-0.5, 1e-8)` para ternário $C^1$ (`5×` em `.cuh`/`.cu`) |
| `scar_dev_uvv_joint_e8_vernier4_min_mse` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Codificador conjunto `Gosset E8 + Vernier-4` de MSE mínimo |
| `scar_dev_e8_ms_shell_mul` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Extrator 0-ULP de multiplicador de casca `E8-MultiShell` a partir de `shells_u16` (`e8_substrate.cu`) |
| `scar_dev_uvv_joint_e8_ms_vernier4_min_mse_impl` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Decomposição algébrica separável exata $\mathcal{O}(32)$ `<Real>` sobre todas as `961` candidatas `E8-MultiShell + Vernier-4` (`FP32` + `FP64`) |
| `scar_dev_uvv_joint_e8_ms_vernier4_min_mse` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Codificador conjunto `E8-MultiShell + Vernier-4` de MSE mínimo exato $\mathcal{O}(32)$ (`FP32` `amax<=64` + `FP64` `amax>64`, `e8_substrate.cu`) |
| `SCAR_CAYLEY_SCHUR_MAX_SCALE_F64` | `native/include/scar_math_2e.h` | C11 / CUDA | Limiar de rigidez `1e4` para bypass direto `2r x 2r` no solver `Cayley–Woodbury` FP64 |
| `scar_rational_c1_ternary_psi_prime_hardened` | `native/include/scar_math_2e.h` | C11 / CUDA | Derivada ternária $C^5$ endurecida estritamente positiva (`z=0 -> +0.0714`) para caminhos discretos 2-bit |
| `SCAR_C1_PSI_HARD_LAMBDA_F64` | `native/include/scar_math_2e.h` | C11 / CUDA | Peso algébrico `0.05` da derivada endurecida $C^5$ (`3×` em `scar_math_2e.h`) |
| `SCAR_C1_PSI_HARD_TAU1_F64` | `native/include/scar_math_2e.h` | C11 / CUDA | Escala algébrica `0.70` da derivada endurecida $C^5$ (`3×` em `scar_math_2e.h`) |
| `SCAR_P3D_FREQ_PHI` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Frequência razão áurea FP32 (`1.61803398875f`, `Point3D` + `scar_core_encode_tau4`) |
| `SCAR_P3D_FREQ_PI` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Frequência $\pi$ FP32 (`3.14159265359f`, `Point3D` + `scar_core_encode_tau4`) |
| `SCAR_CAYLEY_STRANG_MAX_DT_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limiar `0.50f` do splitting palindrômico Strang 2ª ordem vs fallback Lie–Trotter |
| `scar_core_cayley_strang_use_palindrome` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Predicado `num_tiles > 1 && |dt| <= 0.50f` do palindrômico Strang `2K-1` |
| `scar_core_cayley_strang_num_substeps` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Contagem única de subpassos `2K-1` (Strang) ou `K` (Lie–Trotter) em `Cayley–Woodbury` |
| `scar_core_cayley_strang_substep` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Seletor único `(t_idx, dt_sub)` palindrômico Strang forward/reverse (`C99/Lean/CUDA/MSL`) |
| `scar_core_tri_sym_idx` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice triangular inferior `hi*(hi+1)/2 + lo` para matrizes simétricas `s_vtv`/`s_utu` em `C99/CUDA/MSL` |
| `scar_core_e8_ms_shell_mul_ex_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Lookup 0-ULP diádico de casca `E8-MultiShell` (`M_canon` vs `M_LM`) |
| `scar_core_conway_sloane_encode_vec8_ex` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Codificador $\mathcal{O}(8)$ `Gosset E8` com modo `sym_h8` ($Z_2$-simétrico pulando código `241`) |
| `scar_core_conway_sloane_encode_vec8_fast_f32_ex` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Codificador rápido FP32 $\mathcal{O}(8)$ `Gosset E8` com fallback exato FP64 e modo `sym_h8` |
| `SCAR_MOS_EXEC_FLAG_ENABLED` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Bit `0x01u` de `ScarGpuCayleyMosParams.has_mos` (MoS ativo na GPU) |
| `SCAR_MOS_EXEC_FLAG_DUAL_CONE` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Bit `0x02u` de `ScarGpuCayleyMosParams.has_mos` (Dual-Cone Antitético `MoS` ativo) |
| `SCAR_MOS_DUAL_CONE_EPS_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Regularizador suave `2^-16` do gate Dual-Cone Antitético `MoS` (sem cancelamento) |
| `SCAR_MOS_RMIX_PAIR_SIGN_MASK_U32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Máscara semi-bent+cúbica `0x22D27889u` em $\mathbb{F}_2^5$ garantindo mistura densa `32/32` em $R_{\text{mix}} = H_{64} J_{\text{signed}} H_{64}$ (`C99/MSL/CUDA`) |
| `scar_core_fwht64_inplace_norm_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Transformada `FWHT-64` ortogonal in-place em FP32 (`C99/CUDA/MSL`) |
| `scar_core_mos_rmix_block64_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Misturador anti-simétrico ortogonal Block-64 $R_{\text{mix}} = H_{64} J_{64} H_{64}$ (`C99/Lean/MSL`) |
| `scar_core_mos_dual_cone_gate` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Gate suave Dual-Cone Antitético `MoS` (`C99/CUDA/MSL`) |
| `scar_core_mos_dual_cone_gate_and_deriv` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Gate + derivadas analíticas `(dg_dc0, dg_dc1, dg_dkap, dg_dgam)` Dual-Cone `MoS` (`Lean/CUDA`) |
| `SCAR_P3D_OT_TEMP_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Temperatura `4.0f` do transporte ótimo suave `Tsallis-1.5` em `PointScarFlow 3D` |
| `SCAR_P3D_POLAR_R_MIN_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Raio mínimo `0.50f` da retração polar $\mathbb{R}_+ \times S^2$ em `PointScarFlow 3D` |
| `SCAR_P3D_POLAR_R_MAX_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Raio máximo `1.25f` da retração polar $\mathbb{R}_+ \times S^2$ em `PointScarFlow 3D` |
| `SCAR_P3D_ANTIPODAL_COS_HI_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Cosseno `-0.90f` de entrada na rampa $C^1$ de escape antipodal em `PointScarFlow 3D` |
| `SCAR_P3D_ANTIPODAL_WIDTH_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Largura `0.10f` da rampa $C^1$ de escape antipodal em `PointScarFlow 3D` |
| `SCAR_P3D_ANTIPODAL_TWIST_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Ganho tangente `0.08f` de escape antipodal $C^1$ em `PointScarFlow 3D` |
| `scar_core_tsallis15_probs_small_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Solver thread-local exato `Tsallis-1.5` (`V <= 16`, 0 SMEM, `C99/CUDA/MSL`) |
| `scar_core_p3d_polar_ot_e8_step_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Passo polar $\mathbb{R}_+ \times S^2$ com OT `Tsallis-1.5` e escape antipodal $C^1$ (`C99/CUDA/MSL`) |
| `scar_p3d_polar_ot_e8_step_bwd_f32` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Adjunto analítico reverso exato em FP64 do passo polar `PointScarFlow 3D` (`Lean/CUDA`) |
| `scar_p3d_harmonic_embed64_bwd_f32` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Adjunto analítico exato do embedding harmônico 64D normalizado de `PointScarFlow 3D` (`Lean/CUDA`) |
| `scar_p3d_terminal_ot_loss_and_grad_f32` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Perda terminal suave `Tsallis-1.5` OT + gradiente exato de `PointScarFlow 3D` (zero `argmax`, `Lean/CUDA`) |
| `scar_dev_warp32_fwht64_norm_f32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | `FWHT-64` ortogonal FP32 em registradores warp-32 (0 SMEM, 0 `.local`, Lei 6 pura) |
| `scar_dev_warp32_fwht64_signed_prescaled_f32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | `FWHT-64` Rademacher FP32 pré-escalada em registradores warp-32 (`fwd`/`inv`, 0 SMEM, `e8_substrate.cu`) |
| `scar_dev_warp32_fwht64_norm_f64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | `FWHT-64` ortogonal FP64 em registradores warp-32 (0 SMEM, 0 `.local`, Lei 6 pura) |
| `scar_dev_warp32_rmix64_f64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | $R_{\text{mix}} = H_{64} J_{64} H_{64}$ FP64 em registradores warp-32 (0 SMEM, 0 `.local`) |

### Estado 2 — Uso Único (`<= 1` uso direto ou `1` TU local, Alvo de Promoção Definido)
| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `scar_core_conway_sloane_encode_vec8_ms_fast_f32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`1×` em `e8_substrate.cu`, wrapper `use_lm=0` de `scar_core_conway_sloane_encode_vec8_ms_fast_f32_ex`) |
| `SCAR_BLOCK_CAYLEY_DET_EPS_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`1×` interno em `scar_core_safe_inv_det_f32`) |
| `SCAR_QUANT_E8_PEAK_DIV_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`2.25f`, `1×` interno em `scar_core_quant_build_cands3`) |
| `SCAR_QUANT_E8_RMS_GAIN_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`1.15f`, `1×` interno em `scar_core_quant_build_cands3`) |
| `SCAR_QUANT_E8_RMS_LO_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`0.75f`, `1×` interno em `scar_core_quant_build_cands3`) |
| `scar_core_rademacher0_sign` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`1×` em `scar_infer_shaders.metal`) |
| `scar_ternary_byte_has_invalid_11` | `native/include/scar_math_2e.h` | Já em `scar_math_2e.h` (`1×` em `scar_operator_core.c`) |
| `scar_encode_e8_vec8` | `native/include/scar_math_2e.h` | Já em `scar_math_2e.h` (oráculo de referência 8D exercitado em `test_c99_phase0.c`/`test_titan_cuda.cu`) |
| `scar_encode_d4_vec4` | `native/include/scar_codec_internal.h` | Já em `scar_codec_internal.h` (oráculo 4D delegando a `scar_encode_d4_vec4_soa`, `0` chamadores de produção — exercitado em `test_c99_phase0.c`) |
| `scar_fit_2d_equilibrated_scar_f32` | `native/include/scar_operator_core.h` | Já em `scar_operator_core.h` (wrapper legado 1-eixo `SC2DSCAR v1`, `0` chamadores ativos) |
| `scar_eval_2d_ternary_scar_row_f32` | `native/include/scar_operator_core.h` | Já em `scar_operator_core.h` (avaliador de linha inteira ternária 2D, `0` chamadores de produção — oráculo exercitado em `test_c99_phase0.c`) |
| `scar_eval_2d_ternary_scar_row_ranks_f32` | `native/include/scar_operator_core.h` | Já em `scar_operator_core.h` (avaliador de linha inteira ternária 2D per-rank, `0` chamadores de produção — oráculo exercitado em `test_c99_phase0.c`) |
| `kScarTernaryGridThresh` | `native/src/c99/scar_operator_core.c` | `native/include/scar_operator_core.h` (grade `{ 0.20, 0.35, 0.50, 0.65, 0.80 }` de busca de limiar ternário 2D, `4×` local em `scar_operator_core.c`) |
| `scar_extract_2d_deflated_scratch_add_bytes` | `native/src/c99/scar_operator_core.c` | `native/include/scar_operator_core.h` (orçamento adicional de arena para deflação 2D, `2×` local em `scar_operator_core.c`) |
| `scar_layer_rademacher_sign` | `native/src/cuda/scar_cuda_common.cuh` | Já em `scar_cuda_common.cuh` (oráculo exclusivo de teste `test_titan_cuda.cu`, `0` chamadores de produção) |
| `scar_blocks_gather_bounded_common_f32` | `native/src/c99/scar_codec_simd.c` | `native/include/scar_codec_internal.h` (se outro gather SIMD E8/D4 surgir) |
| `scar_quant_eval_cand_64` | `native/src/c99/scar_codec_simd.c` | `native/include/scar_codec_internal.h` (avaliador de candidato Block-64 `E8`/`E8-MS`/`D4` sobre `ScarD4LutSoA`, `4×` local em `scar_codec_simd.c`) |
| `scar_quantize_block64_custom_soa_impl` | `native/src/c99/scar_codec_simd.c` | `native/include/scar_codec_internal.h` (núcleo único Block-64 compartilhado por `scar_quantize_block64_custom_soa_f32` e `scar_quantize_block64_e8_ms_f32`, `2×` local em `scar_codec_simd.c`) |
| `scar_lean_project_v1_nullspace_block64` | `native/src/c99/scar_lean_cpu.c` | `native/include/scar_operator_core.h` (se outro treinador C99 projetar gradientes no subespaço nulo `V1` Block-64) |
| `scar_lean_update_c1_ternary_elem_i8` | `native/src/c99/scar_lean_cpu.c` | `native/include/scar_operator_core.h` (se outro treinador C99 atualizar cicatrizes ternárias $C^1$ com momento INT8) |
| `scar_lean_quant_sym_i8_row` | `native/src/c99/scar_lean_cpu.c` | `native/include/scar_operator_core.h` (quantizador simétrico INT8 `[-127, +127]` de momento em `scar_lean_cpu.c`, `4×` local) |
| `scar_core_ternary_tail_mask` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`1×` delegado por `scar_ternary_tail_mask`) |
| `scar_core_ternary_byte_has_invalid_11` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`1×` delegado por `scar_ternary_byte_has_invalid_11`) |
| `SCAR_P3D_HALF_PI_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`1.57079632679f`, `1×` em `Point3D`) |
| `SCAR_P3D_FREQ_SILVER` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`2.41421356f`, `1×` em `Point3D`) |
| `SCAR_QMC_DITHER_LO` | `native/include/scar_math_2e.h` | Já em `scar_math_2e.h` (`1e-4f`, `1×` em `scar_noble8_kronecker_dither`) |
| `SCAR_QMC_DITHER_HI` | `native/include/scar_math_2e.h` | Já em `scar_math_2e.h` (`0.9999f`, `1×` em `scar_noble8_kronecker_dither`) |
| `SCAR_TAU_UPDATE_LO_CUDA` | `native/include/scar_model_layout.h` | Já em `scar_model_layout.h` (`-4.0f`, `1×` em `e8_substrate.cu`) |
| `SCAR_TAU_UPDATE_HI_CUDA` | `native/include/scar_model_layout.h` | Já em `scar_model_layout.h` (`4.0f`, `1×` em `e8_substrate.cu`) |
| `SCAR_INIT_TAU_BUS_QKV` | `native/include/scar_model_layout.h` | Já em `scar_model_layout.h` (`0.85f`, `1×` em `scar_container.c`) |
| `SCAR_INIT_TAU_FLOW` | `native/include/scar_model_layout.h` | Já em `scar_model_layout.h` (`0.50f`, `1×` em `scar_container.c`) |
| `scar_threshold_vec_ternary_i8` | `native/src/c99/scar_operator_core.c` | `native/include/scar_operator_core.h` (quantização ternária `{-1,0,+1}` de vetor FP64 por limiar, `4×` local em `scar_operator_core.c`) |
| `SCAR_E8_MS_RADIAL_RMS_TARGET` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`1.50`, alvo radial compressivo `E8-MultiShell`, `1×` em `e8_substrate.cu`) |
| `SCAR_E8_MS_GATE_KURT_MAX_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`3.2f`, `1×` em `scar_core_e8_ms_should_use_lm_block64`) |
| `SCAR_E8_MS_GATE_PLOW_MAX_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`0.02f`, `1×` em `scar_core_e8_ms_should_use_lm_block64`) |
| `SCAR_E8_MS_GATE_LOW_RMS_FRAC_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`0.30f`, `1×` em `scar_core_e8_ms_should_use_lm_block64`) |
| `scar_core_e8_ms_should_use_lm_block64` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (gate Block-64 por curtose + fração de baixa energia `2^E`-prescalado para `M_LM` vs `M_canon`) |

### Estado 3 — Dívida DRY Aberta
- **0 itens.**
