# Categoria A — IEEE-754, Matemática `2^E` de Sterbenz–Dekker, Normas & Solvers Lineares

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `A`** · **`184` Estado 1 + `26` Estado 2 = `210` símbolos (`0` Estado 3)**

## Categoria A — IEEE-754, Matemática `2^E` de Sterbenz–Dekker, Normas & Solvers Lineares

### Estado 1 — Canônico Compartilhado (Reuso Obrigatório, Zero Bypass)
| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `SCAR_IEEE_F32_QNAN_BITS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Bit-pattern `0x7FC00000u` canônico de `qNaN` |
| `SCAR_IEEE_F32_NEG_ZERO_BITS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Bit-pattern `0x80000000u` canônico de `-0.0f` |
| `SCAR_FP16_MAX_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto normal máximo `65504.0f` de IEEE-754 binary16 |
| `SCAR_FP16_ONE_BITS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Bit-pattern `0x3C00u` (`+1.0`) de IEEE-754 binary16 |
| `SCAR_FP16_MAX_LT2_BITS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Bit-pattern `0x3FFFu` (`2.0 - 2^-10`) de IEEE-754 binary16 |
| `SCAR_FP16_TWO_BITS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Bit-pattern `0x4000u` (`+2.0`) de IEEE-754 binary16 (detecção de carry RNE) |
| `SCAR_UNIT_NORM_EPS_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limiar `1e-12f` de norma unitária `2^E` |
| `SCAR_TRICOMPASS_SINGULAR_NORM_MIN_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limiar `1e-4f` singular do `Tri-Compass` |
| `SCAR_TRICOMPASS_SINGULAR_NORM_SQ_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso `1e-8f` de norma quadrática de `h_origin` inicializado (`4×` em C99/MSL) |
| `SCAR_BSCALE_SPLIT_THRESH_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limiar `1.0e35f` de split 2-passos para `bscale` |
| `scar_core_apply_bscale_split_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA | Split 2-passos pós-butterfly de `bscale` (`1024.0f`) quando `\|sc_opt\| > 1.0e35f` (`C99/CUDA`) |
| `SCAR_SAT_FP32_AMAX_FALLBACK_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limiar `1e15f` de saturação segura `amax` em FP32 |
| `SCAR_STATE_UNIT_N2_MAX_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `4.0f` de norma quadrática unitária antes de renormalização |
| `SCAR_STATE_UNIT_N2_MIN_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso `0.25f` de norma quadrática unitária antes de renormalização |
| `SCAR_STATE_UNIT_AMAX_LO_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso `1e-4f` de `amax` para gatilho de renormalização `2^E` de estado unitário |
| `SCAR_STATE_UNIT_AMAX_HI_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `2.0f` de `amax` para gatilho de renormalização `2^E` de estado unitário |
| `SCAR_STATE_UNIT_N2_FALLBACK_EPS_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso `1e-24f` de fallback de norma unitária em MSL |
| `scar_core_popcnt_dir_slot_u64` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Consulta O(1) de diretório POPCNT 64-bit compartilhada por C99, CUDA e MSL |
| `scar_core_splitmix64` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Hash determinístico 64-bit (Zero-Gaussiana, fonte única de `scar_splitmix64`) |
| `scar_core_rademacher_sign` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Sinal determinístico Rademacher `±1.0f` (fonte única de `scar_rademacher_sign`) |
| `SCAR_CAP_RES_DENOM_MIN_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso `1e-6f` do denominador `1 - kappa` na calota esférica $C^1$ |
| `scar_core_isfinite_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Verificação IEEE-754 por bits (imune a `-ffast-math`) |
| `scar_core_sanitize_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | `NaN -> +0.0f`, `±Inf -> ±FLT_MAX` |
| `scar_core_abs_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | `\|x\|` por máscara de bit de sinal |
| `scar_core_pow2_exact_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Potência normal FTZ-imune $2^e$ em FP32 (`[-126, +127]`) |
| `scar_core_pow2_scales_from_amax_2e` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Split 2-fatores `(s1, s2, inv_s1, inv_s2, e)` de Sterbenz–Dekker |
| `scar_core_algebraic_sigmoid_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Sigmoide algébrica $0.5 + 0.5 x / \sqrt{1+x^2}$ (Zero-Exp) |
| `scar_core_clamp_unit_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Clamp seguro em `[0.0f, 1.0f]` (`NaN -> 0.0f`) |
| `scar_core_c1_cap_resonance` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Calota esférica $C^1$ racional com `0.0` fora do cone |
| `scar_core_tricompass_is_singular_norm_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Predicado de singularidade do `Tri-Compass` (`norm < 1e-4f`) |
| `scar_core_bswap16_u32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Byte-swap 16-bit portátil (`SZR6 v2` Big-Endian em C11/CUDA/MSL) |
| `scar_core_bswap32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Byte-swap 32-bit portátil (`SZR6 v2` Big-Endian em C11/CUDA/MSL) |
| `scar_core_bswap64` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Byte-swap 64-bit portátil (`SZR6 v2` Big-Endian em C11/CUDA/MSL) |
| `scar_core_maybe_bswap16_u32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Byte-swap condicional 16-bit (`big_endian ? bswap16 : v`) em `SZR6 v2` e testes |
| `scar_core_maybe_bswap32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Byte-swap condicional 32-bit (`big_endian ? bswap32 : v`) em `SZR6 v2` e testes |
| `scar_core_maybe_bswap64` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Byte-swap condicional 64-bit (`big_endian ? bswap64 : v`) em `SZR6 v2` e testes |
| `scar_core_shr_rne_u64` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Shift-right 64-bit com arredondamento IEEE-754 RNE (`ties-to-even`) para `f32->f64` subnormal e preditor modular inteiro |
| `scar_core_f32_to_f16_bits` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Conversão bit-exata IEEE-754 binary32 -> binary16 RNE única (`scar_f32_to_f16_bits` delega) |
| `scar_core_f32_ldexp_to_f64_bits` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Conversor inteiro 64-bit 0-ULP `ldexp((double)v, exp2)` com RNE subnormal (`2^-1074`), clamp de `exp2_val` `[-4096, 4096]` e clamp `±DBL_MAX` (zero hardware FP64) |
| `scar_core_f32_bits_to_total_order` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Bijeção monotônica IEEE-754 `float32 bits -> uint32` de ordem total 100% FTZ-imune para mediana bitônica GPU (`Metal` + `CUDA`) |
| `scar_core_total_order_to_f32_bits` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Inversa exata `uint32 ordem total -> float32 bits` 100% FTZ-imune para mediana bitônica GPU (`Metal` + `CUDA`) |
| `scar_core_f32_exp2_to_u64_modular_pred` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Preditor modular inteiro RNE 0-ULP para todos os 9 dtypes inteiros/bool `SZR6 v2` (C11/CUDA/MSL) |
| `scar_core_zarr_dtype_natural_align` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Alinhamento escalar `{1,2,4,8}` dos 14 dtypes `SZR6 v2` (despacho unificado por largura em MSL + CUDA) |
| `scar_core_zarr_dtype_is_int` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Predicado de família inteira/bool (`BOOL..U64`) em `SZR6 v2` |
| `scar_core_zarr_dtype_is_complex` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Predicado de família complexa (`C64`/`C128`) em `SZR6 v2` |
| `SCAR_ND_TILE_M` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Largura espacial de tile `128u` dos kernels 3D Tucker (`nd_synth_3d` & `nd_project_3d`) em Metal e CUDA |
| `SCAR_ND_TILE_M_SHIFT` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Shift `7u` (`1u << 7 == 128`) da geometria de tile espacial 3D em Metal e CUDA |
| `SCAR_ND_TILE_T` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Profundidade temporal de tile `8u` dos kernels 3D Tucker (`nd_synth_3d` & `nd_project_3d`) em Metal e CUDA |
| `SCAR_ND_TILE_T_SHIFT` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Shift `3u` (`1u << 3 == 8`) da geometria de tile temporal 3D em Metal e CUDA |
| `SCAR_ND_K_TILE` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Tamanho de fatia de posto `32u` na redução `K` dos kernels 3D Tucker em Metal e CUDA |
| `SCAR_GPU_1D_BLOCK_256` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Tamanho de bloco/threadgroup 1D canônico `256u` nos kernels científicos e de inferência Metal e CUDA |
| `SCAR_METAL_GEMM_O_TILE_ROWS` | `native/include/scar_math_2e_core.inc` | ObjC++ / MSL | Contrato único de `256u` linhas/tile (`s_yacc[256]`) no despacho 2D de `k_e8_fwht64_ternary_gemm` e `k_e8_fwht64_ternary_gemm_pre` |
| `SCAR_METAL_GEMM_MAX_O_TILES` | `native/include/scar_math_2e_core.inc` | ObjC++ / MSL | Limite máximo portátil `65535u` de tiles de saída `o_tiles` em despacho 2D Metal (`4×`) |
| `SCAR_METAL_MAX_MODEL_DIM` | `native/include/scar_math_2e_core.inc` | C11 / ObjC++ / MSL | Teto unificado `2048u` das dimensões de modelo (`d_form`, `d_world`, `d_bus`, `d_key`) em `scar_infer_shaders.metal`, `scar_metal_infer.mm` e no avaliador canônico `scar_engine_cpu.c` |
| `SCAR_GEMM_PRE_FLAG_ROW_ZERO` | `native/include/scar_math_2e_core.inc` | ObjC++ / MSL | Flag `0x0001u` de linha nula/inativa em `ScarGpuGemmPreMeta` (`5×`) |
| `SCAR_GEMM_PRE_FLAG_NEED_2E` | `native/include/scar_math_2e_core.inc` | ObjC++ / MSL | Flag `0x0002u` de escala `2^E` FTZ-imune ativa em `ScarGpuGemmPreMeta` (`4×`) |
| `scar_core_nd_tiles_128x8_u64` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Cálculo de grade `(ceil(M/128), ceil(T/8))` 64-bit overflow-safe compartilhado por Metal e CUDA |
| `scar_core_ceil_div_256_u64` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Cálculo de blocos 1D `ceil(n / 256)` 64-bit overflow-safe compartilhado por Metal e CUDA |
| `SCAR_FLT_TRUE_MIN_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | `2^-149` em FP64 para pisos monotônicos |
| `SCAR_UNIT_NORM_SQ_EPS_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Piso `1e-300` de norma quadrática unitária em FP64 |
| `SCAR_MGS2_ORTHO_FLOOR_SQ_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Piso `1e-12` de ortonormalização `MGS2` em FP64 |
| `scar_f32_to_bits` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Conversão estrita `float -> uint32_t` sem punning UB |
| `scar_bits_to_f32` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Conversão estrita `uint32_t -> float` sem punning UB |
| `scar_f32_abs_bits_to_f64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Conversor seguro de magnitude FP32 em bits (`< 0x7F800000u`) para `double >= 0` (`Metal` + `CUDA` Ruiz) |
| `scar_f64_to_bits` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Conversão estrita `double -> uint64_t` sem punning UB |
| `scar_isfinite_f32` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Verificação IEEE-754 `float` por bits (wrapper `scar_core_isfinite_f32`) |
| `scar_isnan_f32` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Predicado bit-exato de `NaN` FP32 (wrapper `scar_core_isnan_f32`) |
| `ScarSpan64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Intervalo semiaberto 64-bit `[lo, hi)` para verificação global de disjunção Lei 1 |
| `scar_sanitize_f32` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Sanitização `NaN -> 0.0f`, `±Inf -> ±FLT_MAX` (wrapper `scar_core_sanitize_f32`) |
| `scar_pow2_exact_f32` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Potência exata $2^e$ normal em FP32 (`[-126, +127]`) |
| `scar_pow2_scales_from_amax_2e` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Split 2-passos `2^E` em C/C++/CUDA (wrapper `scar_core_pow2_scales_from_amax_2e`) |
| `scar_c1_cap_resonance` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Ressonância de calota esférica $C^1$ racional em C/C++/CUDA |
| `scar_c1_cap_resonance_deriv` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Derivada analítica da calota esférica $C^1$ racional |
| `scar_isfinite_f64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Verificação IEEE-754 `double` por bits (fail-closed) |
| `scar_isnan_f64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Predicado bit-exato de `NaN` FP64 (imune a `-ffast-math`) |
| `scar_f64_exponent` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Extrator exato de expoente `2^E` em IEEE-754 FP64 |
| `scar_pow2_exact_f64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Potência exata $2^e$ normal em FP64 (`[-1022, +1023]`) |
| `SCAR_EXP2_SAFE_CLAMP` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Limite de clamp seguro `[-300, +300]` para potência `2^E` em FP64 |
| `scar_pow2_clamped_f64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Potência exata `2^E` FP64 clampada em `[-SCAR_EXP2_SAFE_CLAMP, +SCAR_EXP2_SAFE_CLAMP]` |
| `scar_scale_pow2_f64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Escalonamento multi-passo exato `v * 2^e` em toda a faixa IEEE-754 FP64 (zero libm, C99 + CUDA) |
| `scar_gf2_mat_times` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Produto matriz×vetor em $\text{GF}(2)$ para `CRC32` incremental (`scar_crc32_shift_zeros`) |
| `scar_safe_inv_sqrt_f64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | $1/\sqrt{x}$ parametrizado por piso `min_sq` (fail-closed -> `0.0`) |
| `scar_unit_inv_norm_f64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | $1/\sqrt{n_2}$ seguro (`> 1e-300` finito -> `0.0` fora) |
| `scar_tricompass_inv_norm_f64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | $1/\sqrt{n_2}$ seguro do `Tri-Compass` (`>= 1e-8` finito) |
| `scar_sat_scale_from_n2_f64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Fator $1/\sqrt{1 + n_2}$ para saturação zero-preserving |
| `scar_gauss_jordan_f64_inline` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Solver Gauss–Jordan FP64 com guarda `n <= 46340`, pivoteamento parcial e rejeição total de `NaN`/`Inf` |
| `scar_apply_bscale_f64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Produto `x_unscaled * bscale` em FP64 antes de unscale `2^E` |
| `scar_clamp_f64_to_f32` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Clamp FP64 finito para `[-FLT_MAX, +FLT_MAX]` (`NaN -> 0.0f`) |
| `scar_unscale_bilateral_2e_f64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Reescalonamento bilateral `2^(re+ce) * rmq * cmq` sem clamp prematuro |
| `scar_unit_row_2e_f32` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Normalização de linha $S^{D-1}$ imune a `1e-42 .. FLT_MAX` |
| `scar_unit_row_bwd_2e_f32` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Pullback tangente Riemanniano $\langle \nabla_x, x \rangle = 0$ em `2^E` |
| `scar_zero_preserving_sat_vec_f32` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Saturação $v/\sqrt{1+\|v\|_2^2}$ preservando zero exato |
| `scar_zero_preserving_sat_bwd_f32` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Adjunto analítico da saturação zero-preserving |
| `scar_f32_to_f16_bits` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Conversão bit-exata IEEE-754 binary16 RNE |
| `scar_core_f16_bits_to_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Decodificador bit-exato IEEE-754 binary16 -> binary32 puro-inteiro FTZ-imune (fonte única de `scar_f16_bits_to_f32` + shaders MSL/CUDA) |
| `scar_core_f16_is_finite_nonzero` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Predicado único de IEEE-754 binary16 finito e não-nulo (`C99` + `Metal MSL` + `CUDA`) |
| `scar_f16_bits_to_f32` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Wrapper `SCAR_HD` que delega a `scar_core_f16_bits_to_f32` |
| `scar_equilibrate_amax_2e_f16` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Equilibração 1-eixo `2^E + FP16` (`[-149, +127]`, teto `0x3FFF`) |
| `scar_decode_equilibration_2e_f16` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Decodificador 1-eixo `2^E + FP16` de fator de equilibração |
| `scar_equilibrate_amax_2e_f64_f16` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Equilibração bilateral Ruiz FP64 (`[-300, +130]`, teto `0x3FFF`) |
| `scar_decode_bilateral_equilibration_2e_f16` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Decodificador bilateral Ruiz `2^E + FP16` (`SC2DSCAR` / `SCARNDv1`) |
| `scar_bilateral_rel_elem_ref_f64` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Referência monotônica de erro relativo 2D/ND (`SC2DSCAR`/`SCARNDv1`) |
| `scar_spd_cholesky_factor_f64` | `native/include/scar_operator_core.h` | C11 / C++20 | Fatoração Cholesky FP64 SPD in-place (modo estrito ou clampado) |
| `scar_spd_cholesky_solve_from_L_f64` | `native/include/scar_operator_core.h` | C11 / C++20 | Resolução triangular `(L L^T) x = b` (suporta `b_rhs == x_out`) |
| `scar_spd_cholesky_solve_f64` | `native/include/scar_operator_core.h` | C11 / C++20 | Solver completo Cholesky FP64 SPD `A x = b` zero-malloc |
| `scar_jacobi_svd_tall_f64` | `native/include/scar_codec_internal.h` | C11 / C++20 | SVD Jacobi exata para matrizes altas (`PPMI-1.5`, `RRR`) |
| `scar_sym_jacobi_eig_f64` | `native/include/scar_codec_internal.h` | C11 / C++20 | Autossolucionador Jacobi simétrico FP64 (subespaços/projetores) |
| `scar_splitmix64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Hash determinístico 64-bit (Zero-Gaussiana) |
| `scar_rademacher_sign` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Sinal determinístico Rademacher `±1.0f` via `splitmix64` |
| `scar_noble8_kronecker_dither` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Dither irracional QMC `Noble-8` determinístico |
| `msl_two_sum` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Soma compensada Knuth `float2` (`3×` em MSL) |
| `msl_two_prod` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Produto exato FMA `float2` (`11×` em MSL) |
| `msl_dd_add` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Adição *double-float* 48-bit (`12×` em MSL) |
| `MslDdExp` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Tipo *double-float* normalizado + expoente 32-bit `(v.x+v.y)*2^e` FTZ/overflow-imune |
| `msl_dd_exp_norm` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Normalizador `MslDdExp` `\|v.x\| in [0.5, 1.0)` (`3×` em MSL) |
| `msl_dd_exp_mul_f32` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Produto exato FTZ/overflow-imune `float * float -> MslDdExp` (`5×` em MSL: oblique + `nd_synth_3d` + `nd_project_3d` + `nd_gram`) |
| `msl_dd_exp_mul_dd` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Produto exato `MslDdExp * float -> MslDdExp` (`5×` em MSL: oblique + `nd_gram`) |
| `msl_dd_exp_add` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Soma 48-bit normalizada `MslDdExp + MslDdExp` (`8×` em MSL) |
| `msl_dd_exp_to_f32_bits` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Conversor final FTZ-imune `MslDdExp -> uint` FP32 bits (`4×` em MSL: oblique + `nd_synth_3d` + `nd_project_3d` + `median_pair`) |
| `msl_tg_reduce_sum_dd_exp` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Redução cooperativa SIMD `MslDdExp` (`96 B` SRAM, `2` barreiras; `2×` em MSL: `oblique_proj` + `nd_gram`) |
| `SCAR_MSL_ND_FLAG_HUGE` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Bit `1u` de magnitude `> 2^+16` no rastreamento de faixa dinâmica 3D Tucker MSL |
| `SCAR_MSL_ND_FLAG_TINY` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Bit `2u` de magnitude `0 < \|v\| < 2^-40` no rastreamento de faixa dinâmica 3D Tucker MSL |
| `msl_nd_range_flags_f32` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Classificador único de bits `{HUGE, TINY}` (`2^+16` / `2^-40`) para prova algébrica 0-FTZ em `nd_synth_3d` & `nd_project_3d` |
| `msl_nd_needs_dd_exp_fallback` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Predicado único de fallback `MslDdExp` (`HUGE || (TINY && \|res\| < 2^-40)`) em `nd_synth_3d` & `nd_project_3d` |
| `msl_szr6_store_scalar` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Gravador escalar unificado por largura `{1,2,4,8}` + `scar_core_maybe_bswap*` em `SZR6 v2` unpack & patch MSL |
| `msl_add_scaled_2e_f32` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Adição escalada `2^E` FTZ-imune em MSL |
| `msl_pow2_scales_from_amax_bits_2e` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Extração de escalas `2^E` por bit-max `uint` 100% FTZ-imune até `2^-149` (`5×` em MSL) |
| `msl_ldexp_2e_ftz_safe` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Escalonamento puro `val * 2^shift_e` bit-exato IEEE-754 RNE até `2^-149` (`14×` em MSL) |
| `msl_scale_2e_ftz_safe` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Escalonamento `2^E` rápido em faixa normal + bit-exato FTZ-imune em `\|shift_e\| > 118` ou entrada/saída subnormal (`8×` em MSL) |
| `msl_round_u64_norm_to_f32` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Arredondador único IEEE-754 RNE `uint64` normalizado (`bit 63 == 1`) + expoente `E` -> `float32` (`2×` em MSL) |
| `msl_unscale_bilateral_prod_2e_f32` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Unscale bilateral 0-ULP FP64-equivalente `((double)v*bscale*rmq)*cmq*2^(re+ce)` em `uint64` puro (`2×` em MSL: `decode` + `enc_rec_bits`) |
| `msl_f16_to_f32` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Decodificador IEEE-754 binary16 -> binary32 em MSL |
| `msl_popcnt_lookup` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Consulta O(1) de máscara POPCNT 64-bit delegando a `scar_core_popcnt_dir_slot_u64` |
| `scar_core_clz32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Contagem pura inteira de zeros à esquerda UB-free (imunidade DAZ em subnormais FP32 `2^E`) |
| `SCAR_FLT_MAX_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limite finito FP32 `3.402823466e+38f` unificado (`14×` em MSL/inc) |
| `SCAR_PI_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Constante $\pi$ em FP64 (`3.14159265358979323846`, compartilhada por C99/Physics/Tests) |
| `SCAR_GOLDEN_PHI_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Razão áurea $\varphi$ em FP64 (`1.6180339887498949`, sementes harmônicas Zero-Gaussianas) |
| `SCAR_GOLDEN_PHI_INV_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Inverso da razão áurea $\varphi^{-1}$ em FP64 (`0.6180339887498949`, chirps Fresnel/D4/Physics) |
| `scar_bits_to_f64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Bit-cast portátil `uint64_t -> double` (`__longlong_as_double` / `memcpy`, `5×` em 4 arquivos) |
| `scar_popcnt_u64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Contagem portátil de bits 64-bit (`__popcll` / `__builtin_popcountll`; `scar_math_2e.h` + `scar_scientific_2d.c`) |
| `SCAR_SCI2D_RUIZ_COL_SPREAD_THRESH_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Limiar `1.0e35` de spread de eixo para escolha adaptativa Ruiz (`scar_operator_core.h` + `scar_operator_core.c`) |
| `scar_core_mulhi_u64` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Produto alto exato `64×64->128` sem `__uint128_t` (`3×` em `scar_core_noble8_kronecker_frac64` + `scar_mulhi_u64`) |
| `scar_core_noble8_kronecker_frac64` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Palavra fracionária 64-bit exata da sequência de Kronecker 128-bit de 24 primos quadráticos (`scar_noble8_kronecker_dither` + `scar_core_noble8_qmc_u01_f32`) |
| `SCAR_QMC_U01_MIN_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso estrito `2^-24` (`5.96046448e-8f`) de quantil QMC em `(0, 1)` |
| `SCAR_QMC_U01_MAX_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto estrito `1 - 2^-24` (`0.99999994f`) de quantil QMC em `(0, 1)` |
| `scar_core_clamp_qmc_u01_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Clamp fail-closed de quantil `u_qmc` em `(0, 1)` (`NaN -> 0.5f`; C99 + CUDA + Metal MSL) |
| `scar_core_isnan_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Predicado bit-exato IEEE-754 de `NaN` FP32 (`scar_isnan_f32` + `scar_core_clamp_qmc_u01_f32`) |
| `scar_core_f32_to_f16_finite_bits` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Quantizador IEEE-754 binary16 assinalado finito (`±65504`, flush `±0/Inf/NaN -> 0`; `BLOCK_MEAN_F16` + `COL_SPIKE_FP16` + `RAW_FP16`) |
| `scar_core_f32_to_f16_pos_scale_bits` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Quantizador IEEE-754 binary16 de escala positiva (`<=0/non-finite -> 0`, `>65504 -> 0x7BFF`; `SC2DSCAR v2` + `SCARENG1`) |
| `scar_core_c1_logistic_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Porta logística $2^E$ racional exata em `[0, 1]` via `scar_core_c1_exp_rate_f32` (zero `libm`, C99 + Metal MSL Marco 3) |
| `scar_core_c1_softpos_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Ativação positiva suave $2^E$ `max(x,0)+2*atanh(u/(2+u))` FTZ-imune e sem cancelamento/overflow (zero `libm`, C99 + Metal MSL Marco 3) |
| `scar_core_c1_decay_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Decaimento $2^E$ em `[0, 1]` via `scar_core_c1_exp_rate_f32(-r)` (zero `libm`, DeltaNet/SCache C99 + Metal MSL Marco 3) |
| `scar_core_c1_exp_rate_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Taxa positiva `2^E` + polinômio grau-6 em `[-87, 88]` estritamente normal FTZ-imune (zero `libm`, C99 + Metal MSL Marco 3) |
| `scar_core_qw4_scache_alpha_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Decaimento multi-escala $C^1$ por cabeça `h/H` do `SCache MH` (`scar_qw4_engine_cpu.c` + `scar_infer_shaders.metal`) |
| `scar_core_qw4_sat_inv_rms_2e_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Inverso da norma esférica $2^E$ com saturação zero-preserving (`sigma_0=1e-3`, FTZ/overflow-imune, C99 + Metal MSL Qw4) |
| `scar_core_qw4_clamp_sal_decay_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Clamp canônico `[0.9f, 0.99999f]` de `sal_decay` Qw4 (`scar_qw4_validate_engine_config` + `scar_core_qw4_biorth_age_factor_f32`) |
| `SCAR_QW4_EMPTY_EXP_SENTINEL` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Sentinela `-1000000` de expoente vazio em Block-GEMV/GEMM `2^E` (`Metal MSL` + `CUDA`, Step 2B) |
| `SCAR_QW4_EMPTY_EXP_FLOOR` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso `-999999` separando expoentes reais de sentinela vazio (`Metal MSL` + `CUDA`, Step 2B) |
| `SCAR_QW4_RAW_ACT_NONE` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Modo `0u` sem ativação em GEMV/GEMM FP16 bruto (`MSL` + `CUDA`, Step 2B) |
| `SCAR_QW4_RAW_ACT_C1_LOGISTIC` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Modo `1u` ativação logística $C^1$ em GEMV/GEMM FP16 bruto (`MSL` + `CUDA`, Step 2B) |
| `SCAR_QW4_RAW_ACT_C1_X_LOGISTIC` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Modo `2u` ativação $x \cdot \sigma_{C^1}(x)$ em GEMV/GEMM FP16 bruto (`MSL` + `CUDA`, Step 2B) |
| `SCAR_QW4_RAW_ACT_TWO_C1_LOGISTIC` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Modo `3u` ativação $2 \cdot \sigma_{C^1}(x)$ em GEMV/GEMM FP16 bruto (`MSL` + `CUDA`, Step 2B) |
| `scar_core_f32_bits_is_pos_finite` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Predicado IEEE-754 de float positivo finito (`>0 && finite`, `MSL` + `CUDA`, Step 2B) |
| `scar_core_f32_bits_is_nonzero_finite` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Predicado IEEE-754 de float não-nulo finito (`!=0 && finite`, `MSL` + `CUDA`, Step 2B) |
| `scar_core_qw4_fwht_inv_sqrt_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Fator exato $1/\sqrt{N}$ para FWHT-64/512/1024 (`MSL` + `CUDA`, Step 2B) |
| `scar_core_qw4_apply_raw_act_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Aplicador único de ativação `SCAR_QW4_RAW_ACT_*` (`MSL` + `CUDA`, Step 2B) |
| `scar_core_qw4_deltanet_gates_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Portas `DeltaNet` `alpha`/`beta` $C^1$ zero-`exp` (`C99` + `MSL` + `CUDA`, Step 2B) |
| `SCAR_QW4_RING_FP16_EXP_MIN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso `-161` de expoente `2^E` de `Ring K/V FP16` cobrindo subnormais `2^-149` (`scar_math_2e_core.inc` + `scar_qw4_containers.c` + Gate 33, Wave 2D-2) |
| `SCAR_QW4_RING_FP16_EXP_MAX` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `115` de expoente `2^E` de `Ring K/V FP16` cobrindo `±FLT_MAX` (`scar_math_2e_core.inc` + `scar_qw4_containers.c` + Gate 33, Wave 2D-2) |
| `SCAR_QW4_RING_FP16_CEIL_ABS_U16` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `0x6FFFu` (`8188`) em `e_store==115` prevenindo carry RNE para `+Inf` em `±FLT_MAX` (`scar_math_2e_core.inc` + Gate 33, Wave 2D-2) |
| `scar_core_qw4_ldexp_bits_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Escalonador puro-inteiro IEEE-754 `x * 2^e` com 0 multiplicações FP e imunidade DAZ/FTZ (`scar_math_2e_core.inc`, Wave 2D-2) |
| `scar_core_qw4_ring_fp16_max_abs_u16` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto exato `|h|` dependente de `e_store` (`0x6FFF` em `115`, `0x7000` em `<115`; `scar_math_2e_core.inc` + `scar_qw4_containers.c` + Gate 33, Wave 2D-2) |
| `scar_core_qw4_ring_fp16_exp_from_amax_u32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Extrator puro-bits de `e_store` por `(slot, hkv)` imune a DAZ/FTZ (`C99` + `MSL` + `CUDA` + Gate 33, Wave 2D-2) |
| `scar_core_qw4_ring_fp16_encode_elem_u16` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Codificador `2^E` FP16 de elemento de `Ring K/V` (`C99` + `MSL` + `CUDA` + Gate 33, Wave 2D-2) |
| `scar_core_qw4_ring_fp16_decode_elem_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Decodificador `2^E` FP16 -> FP32 puro-inteiro (`C99` + `MSL` + `CUDA` + Gate 33, Wave 2D-2) |
| `scar_core_qw4_ring_fp16_pack_exp_u32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Empacotador `(k_exp, v_exp)` 2×int16 -> `uint32_t` (`C99` + `MSL` + `CUDA` + Gate 33, Wave 2D-2) |
| `scar_core_qw4_ring_fp16_unpack_k_exp` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Extrator portátil com extensão de sinal de `k_exp` (`C99` + `MSL` + `CUDA` + `scar_qw4_containers.c` + Gate 33, Wave 2D-2) |
| `scar_core_qw4_ring_fp16_unpack_v_exp` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Extrator portátil com extensão de sinal de `v_exp` (`C99` + `MSL` + `CUDA` + `scar_qw4_containers.c` + Gate 33, Wave 2D-2) |
| `scar_core_frexp_ieee_bits` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | `frexp` puro-inteiro sNaN-safe e imune a AGX FTZ via `scar_core_clz32` (`MSL` + `CUDA` + Gate 37, Stage B-2) |
| `scar_core_sat_add_i32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Soma saturante `int32` UB-free em `[INT32_MIN, INT32_MAX]` para expoentes `2^E` (`6×` em `scar_core_add_scaled_2e_f32`/`scar_core_fma_2e_bits_exp`, Stage B-2) |
| `scar_core_add_scaled_2e_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Adição normalizada em quadro de expoente `2^E` (`diff > 27`, sem overflow `int32` e sem `ldexpf`; `MSL` + `CUDA` + Gate 37, Stage B-2) |
| `scar_core_fma_2e_bits_exp` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | FMA em quadro de expoente `2^E` com `extra_e` a partir de bits IEEE-754 (`MSL` + `CUDA`, Stage B-2) |
| `scar_core_fma_2e_bits` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Wrapper `extra_e=0` de `scar_core_fma_2e_bits_exp` (`MSL` + `CUDA`, Stage B-2) |
| `scar_core_f16_bits_to_f32_finite` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Decodificador sanitizado FP16->FP32 (`NaN`/`Inf` -> `0.0f`, subnormais AGX FTZ-imunes; `MSL` + `CUDA` + Gate 37, Stage B-2) |

### Estado 2 — Uso Único (`<= 1` uso direto ou `1` TU local, Alvo de Promoção Definido)
| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `scar_mulhi_u64` | `native/include/scar_math_2e.h` | Já em `scar_math_2e.h` (alias compatível delegando para `scar_core_mulhi_u64`) |
| `SCAR_BSCALE_SPLIT_FACTOR_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`1024.0f`, `2×` interno em `scar_core_apply_bscale_split_f32`; promover no 2º consumidor direto) |
| `scar_core_c1_cap_resonance_deriv` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`1×` delegado por `scar_c1_cap_resonance_deriv`) |
| `SCAR_SCI2D_RUIZ_ID_LO_F64` | `native/include/scar_math_2e.h` | Já em `scar_math_2e.h` (`0.25`, `1×` interno em `scar_sci2d_ruiz_equilibrate_elem_f64`; promover no 2º consumidor direto) |
| `SCAR_SCI2D_RUIZ_ID_HI_F64` | `native/include/scar_math_2e.h` | Já em `scar_math_2e.h` (`4.0`, `1×` interno em `scar_sci2d_ruiz_equilibrate_elem_f64`; promover no 2º consumidor direto) |
| `SCAR_GPU_1D_BLOCK_256_SHIFT` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`8u`, `1×` interno em `scar_core_ceil_div_256_u64`; promover no 2º consumidor direto) |
| `SCAR_GEMM_2E_DEADBAND_LO_BITS` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`0x3F000000u` = `0.5f`, limite inferior da banda morta `2^E` em `msl_e8_gemm_row_2e_prep`) |
| `SCAR_GEMM_2E_DEADBAND_HI_BITS` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`0x3F800000u` = `1.0f`, limite superior da banda morta `2^E` em `msl_e8_gemm_row_2e_prep`) |
| `SCAR_MSL_FTZ_SAFE_EXP_MAX` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (`118`, `2×` interno em `msl_scale_2e_ftz_safe`; promover no 2º uso direto) |
| `SCAR_MSL_ND_HUGE_MAG_BITS` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (`0x47800000u` = `2^+16`, `1×` interno em `msl_nd_range_flags_f32`) |
| `SCAR_MSL_ND_TINY_MAG_BITS` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (`0x2B800000u` = `2^-40`, `1×` interno em `msl_nd_range_flags_f32`) |
| `SCAR_MSL_ND_FALLBACK_MAG_BITS` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (`0x2B800000u` = `2^-40`, `1×` interno em `msl_nd_needs_dd_exp_fallback`) |
| `msl_dd_lt` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (`1×` em `msl_sci2d_quantize_blocks_impl`; promover no 2º consumidor MSL) |
| `msl_dd_fma_f32` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (`1×` em `msl_oblique_pass2_elem_fast`; promover no 2º consumidor MSL) |
| `msl_dd_exp_from_f32` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (`1×` em `msl_oblique_pass2_elem_dd_exp`; promover no 2º consumidor MSL) |
| `msl_median_pair_f32_bits` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (média FTZ-imune `MslDdExp` de par mediano par em `scar_metal_sci2d_enc_classify_infill_amax_kernel`, `1×` local) |
| `scar_algebraic_sigmoid_f32` | `native/include/scar_math_2e.h` | Já em `scar_math_2e.h` (oráculo exclusivo de teste em `test_c99_phase0.c`/overlay `scar_b2b`, `0` chamadores de produção) |
| `scar_sc2_gram_sym_f64` | `native/src/c99/scar_scientific_scache_proj.c` | `native/include/scar_operator_core.h` (se outro módulo C99 calcular Gram simétrico `C @ C^T`) |
| `SCAR_QW4_SAT_RADIUS_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`1.0e-3f`, `2×` interno em `scar_core_qw4_sat_inv_rms_2e_f32`; promover no 2º consumidor direto) |
| `scar_cap_inv_norm_f64` | `native/include/scar_math_2e.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_isfinite_f64` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_TRICOMPASS_SINGULAR_NORM_SQ_F64` | `native/include/scar_math_2e.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_f64_exponent` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_noble8_kronecker_dither` | `native/src/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_QW4_RING_FP16_EXP_SHIFT` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (shift `13` interno a `scar_core_qw4_ring_fp16_exp_from_amax_u32`, Wave 2D-2) |
| `SCAR_QW4_RING_FP16_NORM_MAX_U16` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (teto normalizado `0x7000u` interno a `scar_core_qw4_ring_fp16_max_abs_u16`, Wave 2D-2) |

### Estado 3 — Dívida DRY Aberta
- **0 itens.**
