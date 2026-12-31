# Catálogo DRY — Core — IEEE-754, `2^E` Sterbenz–Dekker, Normas, `0-ULP`, Cholesky/Jacobi & `Ruiz`

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `CORE1`** · **`157` Estado 1 + `19` Estado 2 = `176` símbolos (`0` Estado 3)**

### Estado 1 — Canônico Compartilhado (`>= 2` usos ativos)

| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `SCAR_IEEE_F32_QNAN_BITS` | `native/include/core/scar_math_2e_core.inc` | All | Bit-pattern `0x7FC00000u` canônico de `qNaN` |
| `SCAR_IEEE_F32_NEG_ZERO_BITS` | `native/include/core/scar_math_2e_core.inc` | All | Bit-pattern `0x80000000u` canônico de `-0.0f` |
| `SCAR_FP16_MAX_F32` | `native/include/core/scar_math_2e_core.inc` | All | Teto normal máximo `65504.0f` de IEEE-754 binary16 |
| `SCAR_FP16_ONE_BITS` | `native/include/core/scar_math_2e_core.inc` | All | Bit-pattern `0x3C00u` (`+1.0`) de IEEE-754 binary16 |
| `SCAR_FP16_MAX_LT2_BITS` | `native/include/core/scar_math_2e_core.inc` | All | Bit-pattern `0x3FFFu` (`2.0 - 2^-10`) de IEEE-754 binary16 |
| `SCAR_FP16_TWO_BITS` | `native/include/core/scar_math_2e_core.inc` | All | Bit-pattern `0x4000u` (`+2.0`) de IEEE-754 binary16 (detecção de carry RNE) |
| `SCAR_UNIT_NORM_EPS_F32` | `native/include/core/scar_math_2e_core.inc` | All | Limiar `1e-12f` de norma unitária `2^E` |
| `SCAR_TRICOMPASS_SINGULAR_NORM_MIN_F32` | `native/include/core/scar_math_2e_core.inc` | All | Limiar `1e-4f` singular do `Tri-Compass` |
| `SCAR_TRICOMPASS_SINGULAR_NORM_SQ_F32` | `native/include/core/scar_math_2e_core.inc` | All | Piso `1e-8f` de norma quadrática de `h_origin` inicializado |
| `SCAR_BSCALE_SPLIT_THRESH_F32` | `native/include/core/scar_math_2e_core.inc` | All | Limiar `1.0e35f` de split 2-passos para `bscale` |
| `scar_core_apply_bscale_split_f32` | `native/include/core/scar_math_2e_core.inc` | All | Split 2-passos pós-butterfly de `bscale` (`1024.0f`) quando `\|sc_opt\| > 1.0e35f` |
| `SCAR_SAT_FP32_AMAX_FALLBACK_F32` | `native/include/core/scar_math_2e_core.inc` | All | Limiar `1e15f` de saturação segura `amax` em FP32 |
| `SCAR_STATE_UNIT_N2_MAX_F32` | `native/include/core/scar_math_2e_core.inc` | All | Teto `4.0f` de norma quadrática unitária antes de renormalização |
| `SCAR_STATE_UNIT_N2_MIN_F32` | `native/include/core/scar_math_2e_core.inc` | All | Piso `0.25f` de norma quadrática unitária antes de renormalização |
| `SCAR_STATE_UNIT_AMAX_LO_F32` | `native/include/core/scar_math_2e_core.inc` | All | Piso `1e-4f` de `amax` para gatilho de renormalização `2^E` de estado unitário |
| `SCAR_STATE_UNIT_AMAX_HI_F32` | `native/include/core/scar_math_2e_core.inc` | All | Teto `2.0f` de `amax` para gatilho de renormalização `2^E` de estado unitário |
| `SCAR_STATE_UNIT_N2_FALLBACK_EPS_F32` | `native/include/core/scar_math_2e_core.inc` | All | Piso `1e-24f` de fallback de norma unitária em MSL |
| `scar_core_popcnt_dir_slot_u64` | `native/include/core/scar_math_2e_core.inc` | All | Consulta O(1) de diretório POPCNT 64-bit |
| `scar_core_splitmix64` | `native/include/core/scar_math_2e_core.inc` | All | Hash determinístico 64-bit (Zero-Gaussiana, fonte única de `scar_splitmix64`) |
| `scar_core_rademacher_sign` | `native/include/core/scar_math_2e_core.inc` | All | Sinal determinístico Rademacher `±1.0f` (fonte única de `scar_rademacher_sign`) |
| `SCAR_CAP_RES_DENOM_MIN_F32` | `native/include/core/scar_math_2e_core.inc` | All | Piso `1e-6f` do denominador `1 - kappa` na calota esférica $C^1$ |
| `scar_core_isfinite_f32` | `native/include/core/scar_math_2e_core.inc` | All | Verificação IEEE-754 por bits (imune a `-ffast-math`) |
| `SCAR_FAST_NORM_ABS_LO_BITS` | `native/include/core/scar_math_2e_core.inc` | All | Piso IEEE-754 `0x2B800000u` (`2^-40`) de magnitude normal segura em fast-path |
| `SCAR_FAST_NORM_ABS_HI_BITS` | `native/include/core/scar_math_2e_core.inc` | All | Teto IEEE-754 `0x53800000u` (`2^+40`) de magnitude normal segura em fast-path |
| `scar_core_f32_is_fast_normal` | `native/include/core/scar_math_2e_core.inc` | All | Predicado escalar normal-range `\|x\| \in \{\pm 0\} \cup [2^{-40}, 2^{40}]` rejeitando `NaN`/`Inf`/subnormais |
| `scar_core_sanitize_f32` | `native/include/core/scar_math_2e_core.inc` | All | `NaN -> +0.0f`, `±Inf -> ±FLT_MAX` |
| `scar_core_abs_f32` | `native/include/core/scar_math_2e_core.inc` | All | `\|x\|` por máscara de bit de sinal |
| `scar_core_pow2_exact_f32` | `native/include/core/scar_math_2e_core.inc` | All | Potência normal FTZ-imune $2^e$ em FP32 (`[-126, +127]`) |
| `scar_core_pow2_scales_from_amax_2e` | `native/include/core/scar_math_2e_core.inc` | All | Split 2-fatores `(s1, s2, inv_s1, inv_s2, e)` de Sterbenz–Dekker |
| `scar_core_algebraic_sigmoid_f32` | `native/include/core/scar_math_2e_core.inc` | All | Sigmoide algébrica $0.5 + 0.5 x / \sqrt{1+x^2}$ (Zero-Exp) |
| `scar_core_clamp_unit_f32` | `native/include/core/scar_math_2e_core.inc` | All | Clamp seguro em `[0.0f, 1.0f]` (`NaN -> 0.0f`) |
| `scar_core_c1_cap_resonance` | `native/include/core/scar_math_2e_core.inc` | All | Calota esférica $C^1$ racional com `0.0` fora do cone |
| `scar_core_tricompass_is_singular_norm_f32` | `native/include/core/scar_math_2e_core.inc` | All | Predicado de singularidade do `Tri-Compass` (`norm < 1e-4f`) |
| `scar_core_bswap16_u32` | `native/include/core/scar_math_2e_core.inc` | All | Byte-swap 16-bit portátil (`SZR6 v2` Big-Endian em C11/CUDA/MSL) |
| `scar_core_bswap32` | `native/include/core/scar_math_2e_core.inc` | All | Byte-swap 32-bit portátil (`SZR6 v2` Big-Endian em C11/CUDA/MSL) |
| `scar_core_bswap64` | `native/include/core/scar_math_2e_core.inc` | All | Byte-swap 64-bit portátil (`SZR6 v2` Big-Endian em C11/CUDA/MSL) |
| `scar_core_maybe_bswap16_u32` | `native/include/core/scar_math_2e_core.inc` | All | Byte-swap condicional 16-bit (`big_endian ? bswap16 : v`) em `SZR6 v2` e testes |
| `scar_core_maybe_bswap32` | `native/include/core/scar_math_2e_core.inc` | All | Byte-swap condicional 32-bit (`big_endian ? bswap32 : v`) em `SZR6 v2` e testes |
| `scar_core_maybe_bswap64` | `native/include/core/scar_math_2e_core.inc` | All | Byte-swap condicional 64-bit (`big_endian ? bswap64 : v`) em `SZR6 v2` e testes |
| `scar_core_shr_rne_u64` | `native/include/core/scar_math_2e_core.inc` | All | Shift-right 64-bit com arredondamento IEEE-754 RNE (`ties-to-even`) para `f32->f64` subnormal e preditor modular inteiro |
| `scar_core_f32_to_f16_bits` | `native/include/core/scar_math_2e_core.inc` | All | Conversão bit-exata IEEE-754 binary32 -> binary16 RNE única (`scar_f32_to_f16_bits` delega) |
| `scar_core_f32_ldexp_to_f64_bits` | `native/include/core/scar_math_2e_core.inc` | All | Conversor inteiro 64-bit 0-ULP `ldexp((double)v, exp2)` com RNE subnormal (`2^-1074`), clamp de `exp2_val` `[-4096, 4096]` e clamp `±DBL_MAX` (zero hardware FP64) |
| `scar_core_f32_bits_to_total_order` | `native/include/core/scar_math_2e_core.inc` | All | Bijeção monotônica IEEE-754 `float32 bits -> uint32` de ordem total 100% FTZ-imune para mediana bitônica GPU |
| `scar_core_total_order_to_f32_bits` | `native/include/core/scar_math_2e_core.inc` | All | Inversa exata `uint32 ordem total -> float32 bits` 100% FTZ-imune para mediana bitônica GPU |
| `scar_core_f32_exp2_to_u64_modular_pred` | `native/include/core/scar_math_2e_core.inc` | All | Preditor modular inteiro RNE 0-ULP para todos os 9 dtypes inteiros/bool `SZR6 v2` (C11/CUDA/MSL) |
| `scar_core_zarr_dtype_natural_align` | `native/include/core/scar_math_2e_core.inc` | All | Alinhamento escalar `{1,2,4,8}` dos 14 dtypes `SZR6 v2` (despacho unificado por largura em MSL + CUDA) |
| `scar_core_zarr_dtype_is_int` | `native/include/core/scar_math_2e_core.inc` | All | Predicado de família inteira/bool (`BOOL..U64`) em `SZR6 v2` |
| `scar_core_zarr_dtype_is_complex` | `native/include/core/scar_math_2e_core.inc` | All | Predicado de família complexa (`C64`/`C128`) em `SZR6 v2` |
| `SCAR_ND_TILE_M` | `native/include/core/scar_math_2e_core.inc` | All | Largura espacial de tile `128u` dos kernels 3D Tucker (`nd_synth_3d` & `nd_project_3d`) em Metal e CUDA |
| `SCAR_ND_TILE_M_SHIFT` | `native/include/core/scar_math_2e_core.inc` | All | Shift `7u` (`1u << 7 == 128`) da geometria de tile espacial 3D em Metal e CUDA |
| `SCAR_ND_TILE_T` | `native/include/core/scar_math_2e_core.inc` | All | Profundidade temporal de tile `8u` dos kernels 3D Tucker (`nd_synth_3d` & `nd_project_3d`) em Metal e CUDA |
| `SCAR_ND_TILE_T_SHIFT` | `native/include/core/scar_math_2e_core.inc` | All | Shift `3u` (`1u << 3 == 8`) da geometria de tile temporal 3D em Metal e CUDA |
| `SCAR_ND_K_TILE` | `native/include/core/scar_math_2e_core.inc` | All | Tamanho de fatia de posto `32u` na redução `K` dos kernels 3D Tucker em Metal e CUDA |
| `SCAR_GPU_1D_BLOCK_256` | `native/include/core/scar_math_2e_core.inc` | All | Tamanho de bloco/threadgroup 1D canônico `256u` nos kernels científicos e de inferência Metal e CUDA |
| `SCAR_METAL_GEMM_O_TILE_ROWS` | `native/include/core/scar_math_2e_core.inc` | All | Contrato único de `256u` linhas/tile (`s_yacc[256]`) no despacho 2D de `k_e8_fwht64_ternary_gemm` e `k_e8_fwht64_ternary_gemm_pre` |
| `SCAR_METAL_GEMM_MAX_O_TILES` | `native/include/core/scar_math_2e_core.inc` | All | Limite máximo portátil `65535u` de tiles de saída `o_tiles` em despacho 2D Metal |
| `SCAR_METAL_MAX_MODEL_DIM` | `native/include/core/scar_math_2e_core.inc` | All | Teto unificado `2048u` das dimensões de modelo (`d_form`, `d_world`, `d_bus`, `d_key`) em `scar_titan_shaders.metal`, `scar_metal_infer.mm` e no avaliador canônico `scar_engine_cpu.c` |
| `SCAR_GEMM_PRE_FLAG_ROW_ZERO` | `native/include/core/scar_math_2e_core.inc` | All | Flag `0x0001u` de linha nula/inativa em `ScarGpuGemmPreMeta` |
| `SCAR_GEMM_PRE_FLAG_NEED_2E` | `native/include/core/scar_math_2e_core.inc` | All | Flag `0x0002u` de escala `2^E` FTZ-imune ativa em `ScarGpuGemmPreMeta` |
| `scar_core_nd_tiles_128x8_u64` | `native/include/core/scar_math_2e_core.inc` | All | Cálculo de grade `(ceil(M/128), ceil(T/8))` 64-bit overflow-safe |
| `scar_core_ceil_div_256_u64` | `native/include/core/scar_math_2e_core.inc` | All | Cálculo de blocos 1D `ceil(n / 256)` 64-bit overflow-safe |
| `SCAR_FLT_TRUE_MIN_F64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | `2^-149` em FP64 para pisos monotônicos |
| `SCAR_UNIT_NORM_SQ_EPS_F64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Piso `1e-300` de norma quadrática unitária em FP64 |
| `SCAR_MGS2_ORTHO_FLOOR_SQ_F64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Piso `1e-12` de ortonormalização `MGS2` em FP64 |
| `scar_f32_to_bits` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Conversão estrita `float -> uint32_t` sem punning UB |
| `scar_bits_to_f32` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Conversão estrita `uint32_t -> float` sem punning UB |
| `scar_f32_abs_bits_to_f64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Conversor seguro de magnitude FP32 em bits (`< 0x7F800000u`) para `double >= 0` (`Metal` + `CUDA` Ruiz) |
| `scar_f64_to_bits` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Conversão estrita `double -> uint64_t` sem punning UB |
| `scar_isfinite_f32` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Verificação IEEE-754 `float` por bits (wrapper `scar_core_isfinite_f32`) |
| `scar_isnan_f32` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Predicado bit-exato de `NaN` FP32 (wrapper `scar_core_isnan_f32`) |
| `ScarSpan64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Intervalo semiaberto 64-bit `[lo, hi)` para verificação global de disjunção Lei 1 |
| `scar_sanitize_f32` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Sanitização `NaN -> 0.0f`, `±Inf -> ±FLT_MAX` (wrapper `scar_core_sanitize_f32`) |
| `scar_pow2_exact_f32` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Potência exata $2^e$ normal em FP32 (`[-126, +127]`) |
| `scar_pow2_scales_from_amax_2e` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Split 2-passos `2^E` em C/C++/CUDA (wrapper `scar_core_pow2_scales_from_amax_2e`) |
| `scar_c1_cap_resonance` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Ressonância de calota esférica $C^1$ racional em C/C++/CUDA |
| `scar_c1_cap_resonance_deriv` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Derivada analítica da calota esférica $C^1$ racional |
| `scar_isfinite_f64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Verificação IEEE-754 `double` por bits (fail-closed) |
| `scar_isnan_f64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Predicado bit-exato de `NaN` FP64 (imune a `-ffast-math`) |
| `scar_f64_exponent` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Extrator exato de expoente `2^E` em IEEE-754 FP64 |
| `scar_pow2_exact_f64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Potência exata $2^e$ normal em FP64 (`[-1022, +1023]`) |
| `SCAR_EXP2_SAFE_CLAMP` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Limite de clamp seguro `[-300, +300]` para potência `2^E` em FP64 |
| `scar_pow2_clamped_f64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Potência exata `2^E` FP64 clampada em `[-SCAR_EXP2_SAFE_CLAMP, +SCAR_EXP2_SAFE_CLAMP]` |
| `scar_scale_pow2_f64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Escalonamento multi-passo exato `v * 2^e` em toda a faixa IEEE-754 FP64 (zero libm) |
| `scar_gf2_mat_times` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Produto matriz×vetor em $\text{GF}(2)$ para `CRC32` incremental |
| `scar_safe_inv_sqrt_f64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | $1/\sqrt{x}$ parametrizado por piso `min_sq` (fail-closed -> `0.0`) |
| `scar_unit_inv_norm_f64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | $1/\sqrt{n_2}$ seguro (`> 1e-300` finito -> `0.0` fora) |
| `scar_tricompass_inv_norm_f64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | $1/\sqrt{n_2}$ seguro do `Tri-Compass` (`>= 1e-8` finito) |
| `scar_sat_scale_from_n2_f64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Fator $1/\sqrt{1 + n_2}$ para saturação zero-preserving |
| `scar_gauss_jordan_f64_inline` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Solver Gauss–Jordan FP64 com guarda `n <= 46340`, pivoteamento parcial e rejeição total de `NaN`/`Inf` |
| `scar_apply_bscale_f64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Produto `x_unscaled * bscale` em FP64 antes de unscale `2^E` |
| `scar_clamp_f64_to_f32` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Clamp FP64 finito para `[-FLT_MAX, +FLT_MAX]` (`NaN -> 0.0f`) |
| `scar_unscale_bilateral_2e_f64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Reescalonamento bilateral `2^(re+ce) * rmq * cmq` sem clamp prematuro |
| `scar_unit_row_2e_f32` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Normalização de linha $S^{D-1}$ imune a `1e-42 .. FLT_MAX` |
| `scar_unit_row_bwd_2e_f32` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Pullback tangente Riemanniano $\langle \nabla_x, x \rangle = 0$ em `2^E` |
| `scar_zero_preserving_sat_vec_f32` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Saturação $v/\sqrt{1+\|v\|_2^2}$ preservando zero exato |
| `scar_zero_preserving_sat_bwd_f32` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Adjunto analítico da saturação zero-preserving |
| `scar_f32_to_f16_bits` | `native/include/core/scar_operator_core.h` | C/C++/CUDA | Conversão bit-exata IEEE-754 binary16 RNE |
| `scar_core_f16_bits_to_f32` | `native/include/core/scar_math_2e_core.inc` | All | Decodificador bit-exato IEEE-754 binary16 -> binary32 puro-inteiro FTZ-imune (fonte única de `scar_f16_bits_to_f32` + shaders MSL/CUDA) |
| `scar_core_f16_is_finite_nonzero` | `native/include/core/scar_math_2e_core.inc` | All | Predicado único de IEEE-754 binary16 finito e não-nulo |
| `scar_f16_bits_to_f32` | `native/include/core/scar_operator_core.h` | C/C++/CUDA | Wrapper `SCAR_HD` que delega a `scar_core_f16_bits_to_f32` |
| `scar_equilibrate_amax_2e_f16` | `native/include/core/scar_operator_core.h` | C/C++/CUDA | Equilibração 1-eixo `2^E + FP16` (`[-149, +127]`, teto `0x3FFF`) |
| `scar_decode_equilibration_2e_f16` | `native/include/core/scar_operator_core.h` | C/C++/CUDA | Decodificador 1-eixo `2^E + FP16` de fator de equilibração |
| `scar_equilibrate_amax_2e_f64_f16` | `native/include/core/scar_operator_core.h` | C/C++/CUDA | Equilibração bilateral Ruiz FP64 (`[-300, +130]`, teto `0x3FFF`) |
| `scar_decode_bilateral_equilibration_2e_f16` | `native/include/core/scar_operator_core.h` | C/C++/CUDA | Decodificador bilateral Ruiz `2^E + FP16` (`SC2DSCAR` / `SCARNDv1`) |
| `scar_bilateral_rel_elem_ref_f64` | `native/include/core/scar_operator_core.h` | C/C++/CUDA | Referência monotônica de erro relativo 2D/ND (`SC2DSCAR`/`SCARNDv1`) |
| `scar_spd_cholesky_factor_f64` | `native/include/core/scar_operator_core.h` | C/C++ | Fatoração Cholesky FP64 SPD in-place (modo estrito ou clampado) |
| `scar_spd_cholesky_solve_from_L_f64` | `native/include/core/scar_operator_core.h` | C/C++ | Resolução triangular `(L L^T) x = b` (suporta `b_rhs == x_out`) |
| `scar_spd_cholesky_solve_f64` | `native/include/core/scar_operator_core.h` | C/C++ | Solver completo Cholesky FP64 SPD `A x = b` zero-malloc |
| `scar_jacobi_svd_tall_f64` | `native/include/core/scar_codec_internal.h` | C/C++ | SVD Jacobi exata para matrizes altas (`PPMI-1.5`, `RRR`) |
| `scar_sym_jacobi_eig_f64` | `native/include/core/scar_codec_internal.h` | C/C++ | Autossolucionador Jacobi simétrico FP64 (subespaços/projetores) |
| `scar_splitmix64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Hash determinístico 64-bit (Zero-Gaussiana) |
| `scar_rademacher_sign` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Sinal determinístico Rademacher `±1.0f` via `splitmix64` |
| `scar_noble8_kronecker_dither` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Dither irracional QMC `Noble-8` determinístico |
| `scar_core_clz32` | `native/include/core/scar_math_2e_core.inc` | All | Contagem pura inteira de zeros à esquerda UB-free (imunidade DAZ em subnormais FP32 `2^E`) |
| `SCAR_FLT_MAX_F32` | `native/include/core/scar_math_2e_core.inc` | All | Limite finito FP32 `3.402823466e+38f` unificado |
| `SCAR_PI_F64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Constante $\pi$ em FP64 (`3.14159265358979323846`, compartilhada por C99/Physics/Tests) |
| `SCAR_GOLDEN_PHI_F64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Razão áurea $\varphi$ em FP64 (`1.6180339887498949`, sementes harmônicas Zero-Gaussianas) |
| `SCAR_GOLDEN_PHI_INV_F64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Inverso da razão áurea $\varphi^{-1}$ em FP64 (`0.6180339887498949`, chirps Fresnel/D4/Physics) |
| `scar_bits_to_f64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Bit-cast portátil `uint64_t -> double` (`__longlong_as_double` / `memcpy`, `5×` em 4 arquivos) |
| `scar_popcnt_u64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Contagem portátil de bits 64-bit (`__popcll` / `__builtin_popcountll`) |
| `SCAR_SCI2D_RUIZ_COL_SPREAD_THRESH_F64` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Limiar `1.0e35` de spread de eixo para escolha adaptativa Ruiz |
| `scar_core_mulhi_u64` | `native/include/core/scar_math_2e_core.inc` | All | Produto alto exato `64×64->128` sem `__uint128_t` |
| `scar_core_noble8_kronecker_frac64` | `native/include/core/scar_math_2e_core.inc` | All | Palavra fracionária 64-bit exata da sequência de Kronecker 128-bit de 24 primos quadráticos |
| `SCAR_QMC_U01_MIN_F32` | `native/include/core/scar_math_2e_core.inc` | All | Piso estrito `2^-24` (`5.96046448e-8f`) de quantil QMC em `(0, 1)` |
| `SCAR_QMC_U01_MAX_F32` | `native/include/core/scar_math_2e_core.inc` | All | Teto estrito `1 - 2^-24` (`0.99999994f`) de quantil QMC em `(0, 1)` |
| `scar_core_clamp_qmc_u01_f32` | `native/include/core/scar_math_2e_core.inc` | All | Clamp fail-closed de quantil `u_qmc` em `(0, 1)` (`NaN -> 0.5f`) |
| `scar_core_isnan_f32` | `native/include/core/scar_math_2e_core.inc` | All | Predicado bit-exato IEEE-754 de `NaN` FP32 |
| `scar_core_f32_to_f16_finite_bits` | `native/include/core/scar_math_2e_core.inc` | All | Quantizador IEEE-754 binary16 assinalado finito (`±65504`, flush `±0/Inf/NaN -> 0`; `BLOCK_MEAN_F16` + `COL_SPIKE_FP16` + `RAW_FP16`) |
| `scar_core_f32_to_f16_pos_scale_bits` | `native/include/core/scar_math_2e_core.inc` | All | Quantizador IEEE-754 binary16 de escala positiva (`<=0/non-finite -> 0`, `>65504 -> 0x7BFF`; `SC2DSCAR v2` + `SCARENG1`) |
| `scar_core_c1_logistic_f32` | `native/include/core/scar_math_2e_core.inc` | All | Porta logística $2^E$ racional exata em `[0, 1]` via `scar_core_c1_exp_rate_f32` (zero `libm`) |
| `scar_core_c1_softpos_f32` | `native/include/core/scar_math_2e_core.inc` | All | Ativação positiva suave $2^E$ `max(x,0)+2*atanh(u/(2+u))` FTZ-imune e sem cancelamento/overflow (zero `libm`) |
| `scar_core_c1_decay_f32` | `native/include/core/scar_math_2e_core.inc` | All | Decaimento $2^E$ em `[0, 1]` via `scar_core_c1_exp_rate_f32(-r)` (zero `libm`, DeltaNet/SCache C99 + Metal MSL Marco 3) |
| `scar_core_c1_exp_rate_f32` | `native/include/core/scar_math_2e_core.inc` | All | Taxa positiva `2^E` + polinômio grau-6 em `[-87, 88]` estritamente normal FTZ-imune (zero `libm`) |
| `scar_core_sat_inv_rms_2e_f32` | `native/include/core/scar_math_2e_core.inc` | All | Inverso da norma esférica $2^E$ com saturação zero-preserving (`sigma_0=1e-3`, FTZ/overflow-imune) |
| `scar_core_f32_bits_is_pos_finite` | `native/include/core/scar_math_2e_core.inc` | All | Predicado IEEE-754 de float positivo finito (`>0 && finite`) |
| `scar_core_f32_bits_is_nonzero_finite` | `native/include/core/scar_math_2e_core.inc` | All | Predicado IEEE-754 de float não-nulo finito (`!=0 && finite`) |
| `scar_core_fwht_inv_sqrt_f32` | `native/include/core/scar_math_2e_core.inc` | All | Fator exato $1/\sqrt{N}$ para FWHT-64/512/1024 |
| `scar_core_ldexp_bits_f32` | `native/include/core/scar_math_2e_core.inc` | All | Escalonador puro-inteiro IEEE-754 `x * 2^e` com 0 multiplicações FP e imunidade DAZ/FTZ |
| `scar_core_frexp_ieee_bits` | `native/include/core/scar_math_2e_core.inc` | All | `frexp` puro-inteiro sNaN-safe e imune a AGX FTZ via `scar_core_clz32` |
| `scar_core_sat_add_i32` | `native/include/core/scar_math_2e_core.inc` | All | Soma saturante `int32` UB-free em `[INT32_MIN, INT32_MAX]` para expoentes `2^E` |
| `scar_core_sat_i64_to_i32` | `native/include/core/scar_math_2e_core.inc` | All | Clamp saturante `int64 -> int32` preservando faixa inteira completa `[INT32_MIN, INT32_MAX]` sem overflow em somas de expoentes `2^E` |
| `scar_core_round_u64_norm_to_f32` | `native/include/core/scar_math_2e_core.inc` | All | Arredondador único IEEE-754 RNE `0.0-ULP` de mantissa 64-bit normalizada (`bit 63 == 1`) + expoente `E` -> `float32` (C11/CUDA/MSL) |
| `scar_core_unscale_bilateral_2e_f32` | `native/include/core/scar_math_2e_core.inc` | All | Unscale bilateral Ruiz `2^E + FP16` exato 46-bit `uint64` + `int64 total_e` (`0.0-ULP` vs FP64, FTZ/subnormal-imune em C11/CUDA/MSL) |
| `scar_core_add_scaled_2e_f32` | `native/include/core/scar_math_2e_core.inc` | All | Adição normalizada em quadro de expoente `2^E` (`diff > 27`, sem overflow `int32` e sem `ldexpf`) |
| `scar_core_fma_2e_bits_exp` | `native/include/core/scar_math_2e_core.inc` | All | FMA em quadro de expoente `2^E` com `extra_e` a partir de bits IEEE-754 |
| `scar_core_fma_2e_bits` | `native/include/core/scar_math_2e_core.inc` | All | Wrapper `extra_e=0` de `scar_core_fma_2e_bits_exp` |
| `scar_core_f16_bits_to_f32_finite` | `native/include/core/scar_math_2e_core.inc` | All | Decodificador sanitizado FP16->FP32 (`NaN`/`Inf` -> `0.0f`, subnormais AGX FTZ-imunes) |
| `scar_algebraic_sigmoid_f32` | `native/include/core/scar_math_2e.h` | `C11/C++20/CUDA` | Oráculo exclusivo de teste em `test_c99_phase0.c`/overlay `scar_b2b`, `0` chamadores de produção |
| `SCAR_FP16_EXP_MASK` | `native/include/core/scar_math_2e_core.inc` | `C11/C++20/CUDA/MSL` | Máscara de expoente IEEE-754 binary16 (`0x7C00u`) |
| `SCAR_FP16_NORM_MIN_BITS` | `native/include/core/scar_math_2e_core.inc` | `C11/C++20/CUDA/MSL` | Mínimo normal positivo IEEE-754 binary16 (`0x0400u`, $2^{-14}$) |
| `SCAR_FP16_SIGN_MASK` | `native/include/core/scar_math_2e_core.inc` | `C11/C++20/CUDA/MSL` | Máscara de sinal IEEE-754 binary16 (`0x8000u`) |
| `SCAR_FP16_ABS_MASK` | `native/include/core/scar_math_2e_core.inc` | `C11/C++20/CUDA/MSL` | Máscara de magnitude IEEE-754 binary16 (`0x7FFFu`) |
| `SCAR_FP16_POS_MAX_BITS` | `native/include/core/scar_math_2e_core.inc` | `C11/C++20/CUDA/MSL` | Máximo finito positivo binary16 (`0x7BFFu`, `+65504`) |
| `scar_core_c1_x_logistic_f32` | `native/include/core/scar_math_2e_core.inc` | `C11/C++20/CUDA/MSL` | Ativação auto-comportada $C^1$ `x * c1_logistic(x)` sem `libm`/`SiLU` |
| `scar_core_signed_sqrt_f32` | `native/include/core/scar_math_2e_core.inc` | `C11/C++20/CUDA/MSL` | Raiz quadrada com sinal $2^E$ imune a FTZ (`sign(x)*sqrt(\|x\|)`) |
| `SCAR_ENABLE_V1` | `native/include/core/scar_math_2e_core.inc` | `C11/C++20/CUDA/MSL` | Flag compile-time de fronteira `v1/v2/v3` (`0` padrão = v2/v3 ativo; `1` = legado v1 / Paper 2b) |
| `scar_core_v1_enabled` | `native/include/core/scar_math_2e_core.inc` | `C11/C++20/CUDA/MSL` | Predicado inline canônico `0/1` de `SCAR_ENABLE_V1` compartilhado por todos os backends |

### Estado 2 — Uso Único em Header/Shader Compartilhado (`<= 1` consumidor ativo)

| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `SCAR_BSCALE_SPLIT_FACTOR_F32` | `native/include/core/scar_math_2e_core.inc` | `1024.0f`, `2×` interno em `scar_core_apply_bscale_split_f32` |
| `scar_core_c1_cap_resonance_deriv` | `native/include/core/scar_math_2e_core.inc` | `1×` delegado por `scar_c1_cap_resonance_deriv` |
| `SCAR_SCI2D_RUIZ_ID_LO_F64` | `native/include/core/scar_math_2e.h` | `0.25`, `1×` interno em `scar_sci2d_ruiz_equilibrate_elem_f64` |
| `SCAR_SCI2D_RUIZ_ID_HI_F64` | `native/include/core/scar_math_2e.h` | `4.0`, `1×` interno em `scar_sci2d_ruiz_equilibrate_elem_f64` |
| `SCAR_GPU_1D_BLOCK_256_SHIFT` | `native/include/core/scar_math_2e_core.inc` | `8u`, `1×` interno em `scar_core_ceil_div_256_u64` |
| `SCAR_GEMM_2E_DEADBAND_LO_BITS` | `native/include/core/scar_math_2e_core.inc` | `0x3F000000u` = `0.5f`, limite inferior da banda morta `2^E` em `msl_e8_gemm_row_2e_prep` |
| `SCAR_GEMM_2E_DEADBAND_HI_BITS` | `native/include/core/scar_math_2e_core.inc` | `0x3F800000u` = `1.0f`, limite superior da banda morta `2^E` em `msl_e8_gemm_row_2e_prep` |
| `SCAR_SAT_RADIUS_F32` | `native/include/core/scar_math_2e_core.inc` | `1.0e-3f`, `2×` interno em `scar_core_sat_inv_rms_2e_f32` |
| `scar_cap_inv_norm_f64` | `native/include/core/scar_math_2e.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_TRICOMPASS_SINGULAR_NORM_SQ_F64` | `native/include/core/scar_math_2e.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_FP16_NEG_MAX_BITS` | `native/include/core/scar_math_2e_core.inc` | Máximo finito negativo binary16 (`0xFBFFu`, `-65504`, `1×` em `scar_core_f32_to_f16_finite_bits`) |
| `SCAR_LOG2E_F32` | `native/include/core/scar_math_2e_core.inc` | Constante `log2(e)` FP32 para redução de faixa $2^E$ em `scar_core_c1_exp_rate_f32` |
| `SCAR_EXP2_HORNER_C1_F32` | `native/include/core/scar_math_2e_core.inc` | Coeficiente Horner $c_1$ de $2^f$ em `scar_core_c1_exp_rate_f32` |
| `SCAR_EXP2_HORNER_C2_F32` | `native/include/core/scar_math_2e_core.inc` | Coeficiente Horner $c_2$ de $2^f$ em `scar_core_c1_exp_rate_f32` |
| `SCAR_EXP2_HORNER_C3_F32` | `native/include/core/scar_math_2e_core.inc` | Coeficiente Horner $c_3$ de $2^f$ em `scar_core_c1_exp_rate_f32` |
| `SCAR_EXP2_HORNER_C4_F32` | `native/include/core/scar_math_2e_core.inc` | Coeficiente Horner $c_4$ de $2^f$ em `scar_core_c1_exp_rate_f32` |
| `SCAR_EXP2_HORNER_C5_F32` | `native/include/core/scar_math_2e_core.inc` | Coeficiente Horner $c_5$ de $2^f$ em `scar_core_c1_exp_rate_f32` |
| `SCAR_EXP2_HORNER_C6_F32` | `native/include/core/scar_math_2e_core.inc` | Coeficiente Horner $c_6$ de $2^f$ em `scar_core_c1_exp_rate_f32` |
| `scar_core_clz64` | `native/include/core/scar_math_2e_core.inc` | Contagem pura inteira 64-bit UB-free de zeros à esquerda (`1×` em `scar_core_unscale_bilateral_2e_f32`) |

### Estado 3 — Dívida DRY Aberta

- **0 itens.**
