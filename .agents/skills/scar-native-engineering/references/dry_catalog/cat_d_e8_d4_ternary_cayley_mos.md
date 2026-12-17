# Categoria D — `Gosset E8`, `D4 VQ4`, Ternário $C^1$ `2-bit`, `UVV(8,16)`, `Cayley`, `MoS` & `PointScarFlow 3D`

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `D`** · **`212` Estado 1 + `44` Estado 2 = `256` símbolos (`0` Estado 3)**

## Categoria D — `Gosset E8`, `D4 VQ4`, Ternário $C^1$ `2-bit`, `UVV(8,16)`, `Cayley`, `MoS` & `PointScarFlow 3D`

### Estado 1 — Canônico Compartilhado (Reuso Obrigatório, Zero Bypass)
| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `SCAR_FWHT64_NORM_SCALE` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Escala ortogonal `0.125f` (`1/8`) da `FWHT-64` |
| `SCAR_FWHT64_PRESCALE_DOWN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Pré-escala exata `0.015625f` (`2^-6`) anti-overflow da `FWHT-64` |
| `SCAR_FWHT64_PRESCALE_UP` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Pós-escala exata `8.0f` (`2^+3`) da `FWHT-64` |
| `SCAR_FWHT64_PRESCALE_THRESH_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limiar `5.31691198e36f` de ativação de pré-escala da `FWHT-64` |
| `SCAR_FWHT64_CLAMP_PRE8_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `4.25352958651173079329e37f` (`FLT_MAX/8`) pré-unscale da `FWHT-64` |
| `SCAR_CAYLEY_R_TILE_MAX` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Largura de tile `16` de Lie–Trotter + Schur `2x2` |
| `SCAR_CAYLEY_SCHUR_PIV_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Pivô mínimo `1e-7f` Schur `2x2` em FP32/MSL |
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
| `SCAR_SCI2D_CODEC_D4_VQ4` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Modo canônico `D4 VQ4` em `SC2DSCAR v2/v3` |
| `SCAR_SCI2D_CODEC_GOSSET_E8` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Modo canônico `Gosset E8` em `SC2DSCAR v2/v3` |
| `SCAR_SCI2D_G0_SCALE_SENTINEL` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Sentinela `-1.0f` de bloco Gate G0 puro (`+0.0f` preserva cicatriz ativa) |
| `SCAR_SCI2D_SUBFLAG_RAW_BYPASS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Subflag `0x0001u` de bypass bruto 0-ULP em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Subflag `0x0002u` de equilibração bilateral Ruiz em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_PER_RANK_GAMMA` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Subflag `0x0004u` de ganho per-rank ternário em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_POPCNT_ZMASK` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Subflag `0x0008u` de máscara POPCNT de zeros exatos em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_NEG_ZERO_MASK` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Subflag `0x0010u` de preservação de `-0.0f` em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_ROW_SPIKE_CSR` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Subflag `0x0020u` de patches CSR por linha em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_ADAPTIVE_D4` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Subflag `0x0040u` de codec adaptativo `D4 VQ4` em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_POPCNT_NANMASK` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Subflag `0x0100u` de máscara POPCNT lossless de `NaN`/`sNaN` em `SC2DSCAR v2` |
| `SCAR_CS_PRESCALE_AMAX_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limiar `1.0e6f` de pré-escala `2^E` nos codificadores Conway–Sloane `E8` e `E8-MultiShell` |
| `SCAR_E8_MS_NUM_SHELLS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Número canônico `4u` de cascas radiais não-nulas diádicas 0-ULP de `Gosset E8-MultiShell` |
| `SCAR_E8_MS_SHELL0_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Casca radial 0-ULP `0.50f` (`1/2`) de `Gosset E8-MultiShell` |
| `SCAR_E8_MS_SHELL1_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Casca radial 0-ULP `0.8125f` (`13/16`) de `Gosset E8-MultiShell` |
| `SCAR_E8_MS_SHELL2_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Casca radial 0-ULP `1.125f` (`9/8`) de `Gosset E8-MultiShell` |
| `SCAR_E8_MS_SHELL3_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Casca radial 0-ULP `1.625f` (`13/8`) de `Gosset E8-MultiShell` |
| `scar_core_e8_ms_shell_mul_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Lookup 0-ULP do multiplicador radial diádico 2-bit de `Gosset E8-MultiShell` (`C99/CUDA/MSL`) |
| `scar_core_e8_ms_pack_blk64` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Empacotador 8×2-bit (`uint16_t`) das cascas `E8-MultiShell` por Block-64 (`C99/CUDA/MSL`) |
| `scar_core_e8_ms_unpack_octad` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Desempacotador 2-bit por octade `[0..7]` das cascas `E8-MultiShell` (`C99/CUDA/MSL`) |
| `scar_core_conway_sloane_prepare_vec8` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Preâmbulo único sanitize + pré-escala `2^E` FTZ-immune dos codificadores `E8` e `E8-MultiShell` |
| `scar_core_conway_sloane_best240_vec8` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Maximizador direcional $\mathcal{O}(8)$ sobre as 240 raízes mínimas `E8` compartilhado por 1-casca e `E8-MultiShell` |
| `scar_core_conway_sloane_encode_vec8_ms` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Codificador $\mathcal{O}(8)$ `Gosset E8-MultiShell` 0-ULP (240/240 cones, 5 cascas, `C99/CUDA/MSL`) |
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
| `scar_sci_get_default_d4_lut` | `native/include/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Acessor canônico da LUT `D4 VQ4` 256×4 para codecs científicos GPU/CPU |
| `scar_sci_get_default_d4_soa` | `native/include/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Acessor canônico da LUT `D4 VQ4` transposta `ScarD4LutSoA` 32B-alinhada |
| `scar_sci_get_default_signs64` | `native/include/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Acessor canônico dos 64 sinais científicos `FWHT-64` |
| `scar_sci2d_build_gather_params` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Construtor único de `ScarGpuSci2DGatherParams` (`96B`) para Metal e CUDA |
| `scar_sci2d_validate_decode_args` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Validador fail-closed único dos argumentos de decode matricial `SC2DSCAR v2` (`Metal` + `CUDA`) |
| `scar_sci2d_validate_encode_args` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Validador fail-closed único de encode `SC2DSCAR v2` com `scar_byte_ranges_overlap` e bounds `num_blocks*64*4` (`C99` + `CUDA` + `Metal`) |
| `scar_sci2d_build_enc_prep_params` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Construtor único de `ScarGpuSci2DEncPrepParams` (`32B`) para Metal e CUDA |
| `scar_sci2d_build_enc_rec_params` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Construtor único de `ScarGpuSci2DEncRecParams` (`32B`) para Metal e CUDA |
| `scar_nd_build_gram_params` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Construtor único de `ScarGpuNdGramParams` (`32B`, via `scar_f32_to_bits`) para Metal e CUDA |
| `scar_sci2d_ruiz_equilibrate_elem_f64` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Equilibrador escalar único Ruiz FP64 + deadband `[0.25, 4.0]` (`C99` + `CUDA` Pass 1 & 2) |
| `scar_sci2d_ruiz_choose_col_first_f64` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Decisor único de eixo `col_first` Ruiz (`> 1e35` e `col_spread > row_spread`, `C99` + `CUDA`) |
| `scar_sci2d_pack_padded64_from_2d` | `native/include/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Empacotador único `2D -> [num_blocks * 64]` com zeramento Gate G0 e cauda (`Metal` + `CUDA` `r > 0`) |
| `scar_sci2d_unpack_padded64_to_2d` | `native/include/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Desempacotador único `[num_blocks * 64] -> 2D` + sentinela Gate G0 `-1.0f` (`Metal` + `CUDA` `r > 0`) |
| `ScarSci2DEncBackendOps` | `native/include/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Tabela de hooks de backend GPU para encode unificado `SC2DSCAR v2` (`C99` + `Metal` + `CUDA`) |
| `scar_sci2d_encode_with_backend` | `native/include/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Motor unificado de encode `SC2DSCAR v2` sem duplicação de framing/spikes/CRC32 (`C99` + `Metal` + `CUDA`) |
| `ScarNdEncBackendOps` | `native/include/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Tabela de hooks de backend GPU para encode 3D `SCARNDv1` (`C99` + `Metal` + `CUDA`) |
| `scar_nd_encode_with_backend` | `native/include/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Motor unificado de encode 3D `SCARNDv1` sem duplicação de Gram/Jacobi/framing (`C99` + `Metal` + `CUDA`) |
| `scar_sci2d_validate_quant_blocks_args` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Validador fail-closed único dos argumentos de batch quantize GPU (`Metal` + `CUDA`) |
| `scar_sci2d_build_quant_params` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Construtor único de `ScarGpuSci2DQuantParams` (`32B`) para Metal e CUDA |
| `scar_nd_validate_decode_args` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Validador fail-closed único de decode GPU 3D `SCARNDv1` (`Metal` + `CUDA`) |
| `scar_nd_build_synth_params` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Construtor único de `ScarGpuNdSynthParams` (`32B`) para Metal e CUDA |
| `scar_nd_validate_project_args` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Validador fail-closed único de projeção Tucker 3D `SCARNDv1` (`Metal` + `CUDA`) |
| `ScarZarr3GpuDecodePlan` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Plano único de offsets/tamanhos validados de decode GPU `SZR6 v2` (`Metal` + `CUDA`) |
| `scar_zarr3_nd_prepare_gpu_plan` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Planejador único de offsets `payload/exp2/patches` e `unpack_params` de `SZR6 v2` (`Metal` + `CUDA`) |
| `scar_zarr3_nd_build_unpack_params` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Construtor único de `ScarGpuSzr6UnpackParams` (`32B`) para Metal e CUDA |
| `scar_metal_sci2d_decode_zerocopy` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ | Decodificador matricial completo `SC2DSCAR v2` Zero-Copy em Apple Metal |
| `scar_metal_sci2d_encode_zerocopy` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ | Codificador matricial completo `SC2DSCAR v2` Zero-Copy em Apple Metal |
| `scar_metal_sci2d_quantize_blocks_zerocopy` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ | Quantizador batch Block-64 `E8`/`D4` Zero-Copy em Apple Metal |
| `scar_metal_nd_decode_zerocopy` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ | Decodificador 3D `SCARNDv1` Zero-Copy (single-command-buffer) em Apple Metal |
| `scar_metal_nd_encode_zerocopy` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ | Codificador 3D `SCARNDv1` Zero-Copy (Gram + Tucker + 2D GPU) em Apple Metal |
| `scar_metal_nd_project_3d_zerocopy` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ | Projeção espectral Tucker 3D `SCARNDv1` Zero-Copy em Apple Metal |
| `scar_metal_zarr3_nd_decode_contig_zerocopy` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ | Decodificador contíguo 14-dtype `SZR6 v2` Zero-Copy (single-command-buffer) em Apple Metal |
| `scar_cuda_sci2d_decode_async` | `native/include/scar_scientific_codec.h` | C11 / C++20 / CUDA | Decodificador matricial `SC2DSCAR v2` assíncrono Zero-Sync em CUDA (`nd_decode` + `nd_encode` + `test_titan_cuda.cu`) |
| `scar_cuda_sci2d_quantize_blocks_async` | `native/include/scar_scientific_codec.h` | C11 / C++20 / CUDA | Quantizador batch Block-64 `E8`/`D4` assíncrono Zero-Sync em CUDA (`encode_core_async` + `quantize_padded_2d` + `test_titan_cuda.cu`) |
| `scar_cuda_nd_decode_async` | `native/include/scar_scientific_codec.h` | C11 / C++20 / CUDA | Decodificador 3D `SCARNDv1` assíncrono Zero-Sync em CUDA (`scar_cuda_zarr3_nd_decode_contig_async` + `test_titan_cuda.cu`) |
| `scar_cuda_nd_project_3d_async` | `native/include/scar_scientific_codec.h` | C11 / C++20 / CUDA | Projeção espectral Tucker 3D `SCARNDv1` assíncrona Zero-Sync em CUDA (`cuda_nd_project_3d_hook` + `test_titan_cuda.cu`) |
| `scar_cuda_sci2d_encode_to_buf` | `native/include/scar_scientific_codec.h` | C11 / C++20 / CUDA | Codificador matricial completo `SC2DSCAR v2` em GPU CUDA (`cuda_nd_encode_2d_hook` + `test_titan_cuda.cu`) |
| `SCAR_MUON_DEFAULT_MOMENTUM` | `native/src/cuda/scar_cuda_common.cuh` | CUDA C++20 | Momento padrão `0.90f` do otimizador `Riemannian Muon` |
| `SCAR_MUON_NS_DEFAULT_STEPS` | `native/src/cuda/scar_cuda_common.cuh` | CUDA C++20 | Passos padrão `5` de ortogonalização Newton–Schulz do `Muon` |
| `SCAR_UVV_GRAD_PRESCALE_AMAX_F32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA C++20 | Limiar `1.0e8f` de pré-escalonamento `2^E` de gradientes extremos (`Muon` + `UVV reconstruct`) |
| `SCAR_VORONOI_DELTA_4BIT` | `native/src/cuda/scar_cuda_common.cuh` | CUDA C++20 | Passo diádico `0.1875f` (`3/16`) de Vernier 4-bit `UVV` (atravessa todas as paredes Voronoi `E8`) |
| `SCAR_VORONOI_DELTA_8BIT` | `native/src/cuda/scar_cuda_common.cuh` | CUDA C++20 | Passo diádico `0.01171875f` (`3/256`, aninhamento exato `16:1`) de Vernier 8-bit `UVV` |
| `SCAR_DEKKER_FP16_INV_SCALE` | `native/src/cuda/scar_cuda_common.cuh` | CUDA C++20 | Fator inverso `1/2048` (`2^-11`) do split 2-slice `Dekker-WMMA` FP16 |
| `SCAR_E8_SUBUNIT_NORM_SQ_THRESH` | `native/src/cuda/scar_cuda_common.cuh` | CUDA C++20 | Limiar `0.25` da guarda anti-explosão `was_subunit` no cristal `E8` |
| `SCAR_MAX_STREAM_WORKSPACE_BYTES` | `native/src/cuda/scar_cuda_common.cuh` | CUDA C++20 | Teto `< 4.5 MiB` do workspace de tiles streaming `E8` |
| `SCAR_FAST_SCAR_AP_SEED` | `native/src/cuda/scar_cuda_common.cuh` | CUDA C++20 | Seed determinística `0xA9F16000ULL` para `ap_f16` fast-scar `UVV` |
| `scar_unpack_s4_nibble` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Desempacotador de nibble com sinal 4-bit `UVV` |
| `scar_pack_s4_pair` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Empacotador de par 4-bit `UVV` em `uint8_t` |
| `ScarStreamingE8Accum` | `native/src/cuda/scar_cuda_common.cuh` | CUDA Host | Acumulador de tiles streaming `E8` + `ATLS` (`< 4.5 MiB`) |
| `ScarCudaUscarMirror` | `native/src/cuda/scar_cuda_common.cuh` | CUDA Host | Espelho VRAM Zero-Sync de cartuchos `.uscar v2` (`RRR`) |
| `scar_uvv_vernier_bounds` | `native/src/cuda/scar_cuda_common.cuh` | CUDA C++20 | Envelope homotético `16:1` (`[-128, +112]` / `[-8, +7]`) |
| `scar_uvv_mom_bounds` | `native/src/cuda/scar_cuda_common.cuh` | CUDA C++20 | Limites simétricos de momento INT4/INT8 `UVV` (`[-8, +7]` / `[-127, +127]`; `4×` em `e8_substrate.cu`) |
| `scar_dev_ternary_inv_sigma_f32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Denominador inverso RMS `1/max(0.68*dim^-0.5, 1e-8)` para ternário $C^1$ (`5×` em `.cuh`/`.cu`) |
| `scar_dev_uvv_joint_e8_vernier4_min_mse` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Codificador conjunto `Gosset E8 + Vernier-4` de MSE mínimo (`3×` em `e8_substrate.cu`) |
| `SCAR_CAYLEY_SCHUR_MAX_SCALE_F64` | `native/include/scar_math_2e.h` | C11 / CUDA | Limiar de rigidez `1e4` para bypass direto `2r x 2r` no solver `Cayley–Woodbury` FP64 |
| `scar_rational_c1_ternary_psi_prime_hardened` | `native/include/scar_math_2e.h` | C11 / CUDA | Derivada ternária $C^5$ endurecida estritamente positiva (`z=0 -> +0.0714`) para caminhos discretos 2-bit |

### Estado 2 — Uso Único (`<= 1` uso direto ou `1` TU local, Alvo de Promoção Definido)
| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `SCAR_BLOCK_CAYLEY_DET_EPS_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`1×` interno em `scar_core_safe_inv_det_f32`) |
| `SCAR_QUANT_E8_PEAK_DIV_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`2.25f`, `1×` interno em `scar_core_quant_build_cands3`) |
| `SCAR_QUANT_E8_RMS_GAIN_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`1.15f`, `1×` interno em `scar_core_quant_build_cands3`) |
| `SCAR_QUANT_E8_RMS_LO_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`0.75f`, `1×` interno em `scar_core_quant_build_cands3`) |
| `ScarCudaSci2DEncCoreOut` | `native/include/scar_scientific_codec.h` | Já em `scar_scientific_codec.h` (estrutura de saída device Zero-Sync de `scar_cuda_sci2d_encode_core_async`, `1×` consumidor `scar_scientific_cuda.cu`) |
| `scar_cuda_sci2d_encode_core_async` | `native/include/scar_scientific_codec.h` | Já em `scar_scientific_codec.h` (núcleo device-to-device 100% Zero-Sync `SC2DSCAR v2 r=0` em CUDA, `1×` consumidor `cuda_sci2d_encode_r0_fast_hook`) |
| `scar_cuda_nd_encode_to_buf` | `native/include/scar_scientific_codec.h` | Já em `scar_scientific_codec.h` (API pública CUDA de encode completo 3D `SCARNDv1`; exercitada em `test_titan_cuda.cu`, promover no 2º consumidor) |
| `scar_cuda_gram_sym_f32_async` | `native/include/scar_scientific_codec.h` | Já em `scar_scientific_codec.h` (API pública CUDA de Gram simétrico `Dekker-WMMA`; exercitada atualmente em `test_titan_cuda.cu`, promover no 2º consumidor) |
| `scar_cuda_zarr3_nd_decode_contig_async` | `native/include/scar_scientific_codec.h` | Já em `scar_scientific_codec.h` (API pública CUDA de decode contíguo 14-dtype `SZR6 v2`; exercitada atualmente em `test_titan_cuda.cu`, promover no 2º consumidor) |
| `scar_zarr3_nd_validate_gpu_decode_args` | `native/include/scar_scientific_codec.h` | Já em `scar_scientific_codec.h` (validador Lei 1 de `SZR6 v2`, `1×` interno em `scar_zarr3_nd_prepare_gpu_plan`; promover no 2º chamador direto) |
| `SCAR_SCI2D_SUBFLAG_BIORTH_DUAL` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (subflag `0x0080u` de `SC2DSCAR v2`; `1×` em `scar_scientific_2d.c`) |
| `SCAR_SCI2D_SUBFLAG_KNOWN_MASK` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (máscara `0x01FFu` de validação `SC2DSCAR v2`; `1×` em `scar_scientific_2d.c`) |
| `scar_core_rademacher0_sign` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`1×` em `scar_infer_shaders.metal`) |
| `scar_ternary_byte_has_invalid_11` | `native/include/scar_math_2e.h` | Já em `scar_math_2e.h` (`1×` em `scar_operator_core.c`) |
| `scar_encode_e8_vec8` | `native/include/scar_math_2e.h` | Já em `scar_math_2e.h` (oráculo de referência 8D exercitado em `test_c99_phase0.c`/`test_titan_cuda.cu`) |
| `scar_encode_d4_vec4` | `native/include/scar_codec_internal.h` | Já em `scar_codec_internal.h` (oráculo 4D delegando a `scar_encode_d4_vec4_soa`, `0` chamadores de produção — exercitado em `test_c99_phase0.c`) |
| `scar_fit_2d_equilibrated_scar_f32` | `native/include/scar_operator_core.h` | Já em `scar_operator_core.h` (wrapper legado 1-eixo `SC2DSCAR v1`, `0` chamadores ativos) |
| `scar_eval_2d_ternary_scar_row_f32` | `native/include/scar_operator_core.h` | Já em `scar_operator_core.h` (avaliador de linha inteira ternária 2D, `0` chamadores de produção — oráculo exercitado em `test_c99_phase0.c`) |
| `scar_eval_2d_ternary_scar_row_ranks_f32` | `native/include/scar_operator_core.h` | Já em `scar_operator_core.h` (avaliador de linha inteira ternária 2D per-rank, `0` chamadores de produção — oráculo exercitado em `test_c99_phase0.c`) |
| `scar_cuda_eval_flow_generators_and_mos` | `native/src/cuda/uvv_titan_engine.cu` | `native/src/cuda/scar_cuda_common.cuh` (se outro motor CUDA orquestrar macro-ciclos) |
| `scar_cuda_run_flow_halfstep_fwd` | `native/src/cuda/uvv_titan_engine.cu` | `native/src/cuda/scar_cuda_common.cuh` (se outro motor CUDA orquestrar macro-ciclos) |
| `scar_cuda_run_flow_halfstep_bwd` | `native/src/cuda/uvv_titan_engine.cu` | `native/src/cuda/scar_cuda_common.cuh` (se outro motor CUDA orquestrar macro-ciclos) |
| `scar_cuda_run_mixer_fwd` | `native/src/cuda/uvv_titan_engine.cu` | `native/src/cuda/scar_cuda_common.cuh` (se outro motor CUDA orquestrar macro-ciclos) |
| `scar_cuda_run_mixer_bwd` | `native/src/cuda/uvv_titan_engine.cu` | `native/src/cuda/scar_cuda_common.cuh` (se outro motor CUDA orquestrar macro-ciclos) |
| `scar_sinkhorn_update_dual_kernel` | `native/src/cuda/uvv_titan_engine.cu` | `native/src/cuda/cayley_mos_grouped.cu` (se outro pipeline CUDA usar re-basin Sinkhorn) |
| `scar_atls_compute_ws_layout` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (se outro `.cu` compartilhar workspace `ATLS`) |
| `scar_dev_e8_lut_score_f64` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (escore Voronoi 8D `dot - 0.5*n2` sobre `c_lut_e8`, `2×` local em `e8_substrate.cu`) |
| `scar_dev_warp0_accum_flips` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (redução warp-0 e commit atômico de `flips` `E8`, `4×` local em `e8_substrate.cu`) |
| `scar_dev_unpack_mom_elem` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (desempacotador unificado INT4/INT8 de momento `UVV`, `7×` local em `e8_substrate.cu`) |
| `scar_dev_encode_e8_smem_octad` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (wrapper Law-6 `.shared`-puro `s_wrot[64]` -> `scar_core_conway_sloane_encode_vec8`, `4×` local em `e8_substrate.cu`) |
| `scar_dev_project_bp_delta_tile64` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (projeção fast-scar `bp_delta` 64T com redução única pós-loop, `2×` local em `e8_substrate.cu`) |
| `scar_dev_project_and_consolidate_bp_tile64` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (projeção fast-scar `ap_f16` via `FWHT-64` + consolidação `65%` de `bp_delta`, `2×` local em `e8_substrate.cu`) |
| `kScarTernaryGridThresh` | `native/src/c99/scar_operator_core.c` | `native/include/scar_operator_core.h` (grade `{ 0.20, 0.35, 0.50, 0.65, 0.80 }` de busca de limiar ternário 2D, `4×` local em `scar_operator_core.c`) |
| `scar_extract_2d_deflated_scratch_add_bytes` | `native/src/c99/scar_operator_core.c` | `native/include/scar_operator_core.h` (orçamento adicional de arena para deflação 2D, `2×` local em `scar_operator_core.c`) |
| `scar_layer_rademacher_sign` | `native/src/cuda/scar_cuda_common.cuh` | Já em `scar_cuda_common.cuh` (oráculo exclusivo de teste `test_titan_cuda.cu`, `0` chamadores de produção) |
| `scar_blocks_gather_bounded_common_f32` | `native/src/c99/scar_codec_simd.c` | `native/include/scar_codec_internal.h` (se outro gather SIMD E8/D4 surgir) |
| `scar_quant_eval_cand_64` | `native/src/c99/scar_codec_simd.c` | `native/include/scar_codec_internal.h` (avaliador de candidato Block-64 `E8`/`E8-MS`/`D4` sobre `ScarD4LutSoA`, `4×` local em `scar_codec_simd.c`) |
| `scar_quantize_block64_custom_soa_impl` | `native/src/c99/scar_codec_simd.c` | `native/include/scar_codec_internal.h` (núcleo único Block-64 compartilhado por `scar_quantize_block64_custom_soa_f32` e `scar_quantize_block64_e8_ms_f32`, `2×` local em `scar_codec_simd.c`) |
| `scar_lean_project_v1_nullspace_block64` | `native/src/c99/scar_lean_cpu.c` | `native/include/scar_operator_core.h` (se outro treinador C99 projetar gradientes no subespaço nulo `V1` Block-64) |
| `scar_lean_update_c1_ternary_elem_i8` | `native/src/c99/scar_lean_cpu.c` | `native/include/scar_operator_core.h` (se outro treinador C99 atualizar cicatrizes ternárias $C^1$ com momento INT8) |
| `scar_lean_quant_sym_i8_row` | `native/src/c99/scar_lean_cpu.c` | `native/include/scar_operator_core.h` (quantizador simétrico INT8 `[-127, +127]` de momento em `scar_lean_cpu.c`, `4×` local) |
| `SCAR_CAYLEY_SCHUR_MAX_SCALE_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (limiar rigidez `1e2f` FP32; `1×` em `scar_infer_shaders.metal`) |
| `SCAR_C1_PSI_HARD_LAMBDA_F64` | `native/include/scar_math_2e.h` | Já em `scar_math_2e.h` (`0.05`; `1×` em `scar_rational_c1_ternary_psi_prime_hardened`) |
| `SCAR_C1_PSI_HARD_TAU1_F64` | `native/include/scar_math_2e.h` | Já em `scar_math_2e.h` (`0.70`; `1×` em `scar_rational_c1_ternary_psi_prime_hardened`) |

### Estado 3 — Dívida DRY Aberta
- **0 itens.**
