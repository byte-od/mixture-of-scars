# Catálogo Canônico 3-Estados de Símbolos DRY (`native/`)

> [!IMPORTANT]
> **Consulta Obrigatória no Passo 0b (`AGENTS.md §4.1` & `SKILL.md §5`):**
> Antes de escrever, corrigir ou otimizar qualquer constante, struct ABI, validador, redução GPU, solver, primitiva matemática ou helper em `native/`, consulte este catálogo:
> 1. **Estado 1 — Canônico Compartilhado (`>= 2` usos ativos não-comentário):** reuso **obrigatório**, **zero bypass** (jamais escreva fórmula/constante/loop manual local).
> 2. **Estado 2 — Uso Único (`<= 1` uso ativo em header compartilhado, oráculo exclusivo de teste, ou helper `static` restrito a `1` TU):** ao surgir o **2º consumidor** (ou 2º TU no caso de helper local), é **obrigatório promover primeiro** para o alvo designado (precedência **DRY-First**) e mover a entrada para o Estado 1 na mesma entrega.
> 3. **Estado 3 — Dívida DRY Aberta:** deve permanecer **`0` itens**. Todo símbolo listado nos **Estados 1 e 2** abaixo (1 símbolo verbatim por linha) é validado automaticamente contra código ativo (sem comentários) do seu arquivo-fonte em [verify_native_gates.sh](../scripts/verify_native_gates.sh) (**Gate 3/5 — DRY Catalog Drift Check**, fail-closed).
>
> **Regra Inviolável de GPU:** toda abstração compartilhada consiste exclusivamente em **constantes *compile-time* (`#define`/`constexpr`) e funções *inline*/*device* sem estado (`SCAR_M2E_FN`/`SCAR_HD`/`SCAR_DEV`) — ZERO variáveis globais mutáveis em VRAM**.

---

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
| `SCAR_METAL_GEMM_O_TILE_ROWS` | `native/include/scar_math_2e_core.inc` | ObjC++ / MSL | Contrato único de `256u` linhas/tile (`s_yacc[256]`) no despacho 2D de `k_e8_fwht64_ternary_gemm` |
| `scar_core_nd_tiles_128x8_u64` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Cálculo de grade `(ceil(M/128), ceil(T/8))` 64-bit overflow-safe compartilhado por Metal e CUDA |
| `scar_core_ceil_div_256_u64` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Cálculo de blocos 1D `ceil(n / 256)` 64-bit overflow-safe compartilhado por Metal e CUDA |
| `SCAR_FLT_TRUE_MIN_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | `2^-149` em FP64 para pisos monotônicos |
| `SCAR_UNIT_NORM_SQ_EPS_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Piso `1e-300` de norma quadrática unitária em FP64 |
| `SCAR_TRICOMPASS_SINGULAR_NORM_SQ_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Piso `1e-8` FP64 de norma quadrática singular do `Tri-Compass` / `h_origin` (`2×`) |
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
| `scar_cap_inv_norm_f64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Clamp de teto de norma em FP64 (`1/sqrt(n2)` se `n2 > cap_sq`, senão `1.0`; `4×` em CUDA) |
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
| `scar_f16_bits_to_f32` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Decodificador bit-exato IEEE-754 binary16 -> binary32 |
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
| `scar_dev_isfinite_f64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Verificação IEEE-754 FP64 bit-exata em device |
| `scar_dev_f64_exponent` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Extração de expoente `2^E` FP64 em device |
| `scar_dev_noble8_kronecker_dither` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Dither irracional `Noble-8 QMC` em device |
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

### Estado 2 — Uso Único (`<= 1` uso direto ou `1` TU local, Alvo de Promoção Definido)
| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `SCAR_BSCALE_SPLIT_FACTOR_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`1024.0f`, `2×` interno em `scar_core_apply_bscale_split_f32`; promover no 2º consumidor direto) |
| `SCAR_SCI2D_RUIZ_COL_SPREAD_THRESH_F64` | `native/include/scar_math_2e.h` | Já em `scar_math_2e.h` (`1.0e35`, `1×` interno em `scar_sci2d_ruiz_choose_col_first_f64`; promover no 2º consumidor direto) |
| `SCAR_SCI2D_RUIZ_ID_LO_F64` | `native/include/scar_math_2e.h` | Já em `scar_math_2e.h` (`0.25`, `1×` interno em `scar_sci2d_ruiz_equilibrate_elem_f64`; promover no 2º consumidor direto) |
| `SCAR_SCI2D_RUIZ_ID_HI_F64` | `native/include/scar_math_2e.h` | Já em `scar_math_2e.h` (`4.0`, `1×` interno em `scar_sci2d_ruiz_equilibrate_elem_f64`; promover no 2º consumidor direto) |
| `SCAR_GPU_1D_BLOCK_256_SHIFT` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`8u`, `1×` interno em `scar_core_ceil_div_256_u64`; promover no 2º consumidor direto) |
| `SCAR_MSL_FTZ_SAFE_EXP_MAX` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (`118`, `2×` interno em `msl_scale_2e_ftz_safe`; promover no 2º uso direto) |
| `SCAR_MSL_ND_HUGE_MAG_BITS` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (`0x47800000u` = `2^+16`, `1×` interno em `msl_nd_range_flags_f32`) |
| `SCAR_MSL_ND_TINY_MAG_BITS` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (`0x2B800000u` = `2^-40`, `1×` interno em `msl_nd_range_flags_f32`) |
| `SCAR_MSL_ND_FALLBACK_MAG_BITS` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (`0x2B800000u` = `2^-40`, `1×` interno em `msl_nd_needs_dd_exp_fallback`) |
| `msl_dd_lt` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (`1×` em `msl_sci2d_quantize_blocks_impl`; promover no 2º consumidor MSL) |
| `msl_dd_fma_f32` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (`1×` em `msl_oblique_pass2_elem_fast`; promover no 2º consumidor MSL) |
| `msl_dd_exp_from_f32` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (`1×` em `msl_oblique_pass2_elem_dd_exp`; promover no 2º consumidor MSL) |
| `msl_median_pair_f32_bits` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (média FTZ-imune `MslDdExp` de par mediano par em `scar_metal_sci2d_enc_classify_infill_amax_kernel`, `1×` local) |
| `scar_scache_biorth_recall_unbounded_f32` | `native/include/scar_api.h` | Já na C ABI pública (`scar_api.h`; exercitada atualmente em `test_c99_phase0.c`, `0` chamadores de produção) |
| `scar_algebraic_sigmoid_f32` | `native/include/scar_math_2e.h` | Já em `scar_math_2e.h` (oráculo exclusivo de teste em `test_c99_phase0.c`/`test_titan_cuda.cu`, `0` chamadores de produção) |
| `scar_sc2_gram_sym_f64` | `native/src/c99/scar_scientific_scache_proj.c` | `native/include/scar_operator_core.h` (se outro módulo C99 calcular Gram simétrico `C @ C^T`) |
| `scar_dev_spd_cholesky_factor_f64` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (fatoração Cholesky SPD FP64 in-place com piso diagonal, local em `scache_uscar_rrr.cu`) |
| `scar_dev_spd_cholesky_factor_auto_f64` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (Cholesky SPD FP64 com cálculo automático de piso diagonal, `3×` local em `scache_uscar_rrr.cu`) |

### Estado 3 — Dívida DRY Aberta
- **0 itens.**

---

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
| `SCAR_REFLEX_TEMP_DEFAULT_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Temperatura padrão `8.0f` do sensor reflexo `System 1` |
| `SCAR_REFLEX_LOSS_WEIGHT_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Peso `0.15f` da perda reflexa `System 1` no treino |
| `SCAR_TSALLIS15_SHIFT_MIN_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso `-16.0f` de shift da bisseção `Tsallis-1.5` em FP32/MSL |
| `SCAR_TSALLIS15_PSUM_EPS_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso `1e-20f` de normalização `p_sum` `Tsallis-1.5` em FP32/MSL |
| `SCAR_TSALLIS15_LO_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Piso `-2.0` FP64 da bisseção shift-invariante `Tsallis-1.5` |
| `SCAR_TSALLIS15_PSUM_EPS_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Piso `1e-24` de normalização `p_sum` `Tsallis-1.5` em FP64 |
| `SCAR_TSALLIS15_TIE_TOL_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Tolerância `1e-7` de detecção de empate máximo `Tsallis-1.5` em FP64 |
| `SCAR_TSALLIS15_LOSS_CAP_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Teto finito `1.0e34` da perda Fenchel–Young `Tsallis-1.5` |
| `scar_core_f2_boundary_step_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Regra única `F2` de fronteira/FIR/carry entre janelas |
| `scar_core_rolled64_src_col` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Rotação intra-bloco-64 de fonte de onda |
| `scar_core_rolled64_dst_col` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Rotação intra-bloco-64 inversa (scatter/backward) |
| `scar_core_default_head_scalar_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Seed T=0 canônico de `HEAD_SCALARS[0..15]` (Lean vs Titan) |
| `scar_core_world_support_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Suporte geométrico $0.70\,c_w + 0.30\,c_b$ para `cap_gain` / vácuo `0x00` |
| `scar_core_vocab_token_to_nonvac_byte` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Mapeamento canônico de token para byte UTF-8 não-vácuo (`!= 0x00`) |
| `scar_core_is_delimiter_byte` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Classificador ASCII/controle de delimitador de morfema |
| `scar_head_scalar_update_bounds` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Limites `(lo, hi, lr_mult)` de atualização de `HEAD_SCALARS[0..15]` |
| `SCAR_EXEC_F2_THETA_MAX_F32` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Teto `1.0f` de `f2_coalesce_theta` compartilhado por `SCARFDv9`, `CUDA` e CLIs |
| `SCAR_EXEC_F2_PATCH_BYTES_MIN` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Piso `1u` de `f2_max_patch_bytes` compartilhado por validadores e CLIs |
| `SCAR_EXEC_F2_PATCH_BYTES_MAX` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Teto `64u` de `f2_max_patch_bytes` compartilhado por validadores e CLIs |
| `SCAR_EXEC_GATE_THETA_MAX_F32` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Teto `2.0f` de `s1_g0_theta` / `s2_surprise_theta` (`SCARFDv9`, `CUDA`, CLIs) |
| `SCAR_EXEC_VACUUM_KAPPA_ABS_F32` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Limite simétrico `±2.0f` de `vacuum_kappa` (`SCARFDv9`, validadores) |
| `scar_validate_and_clamp_exec_thresholds` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Validador/clamp único de limiares `F2`/`S1`/`S2`/`vacuum_kappa` |
| `scar_vocab_token_to_nonvac_byte` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Projeção segura de token `v` para byte UTF-8 não-vácuo (`!= 0x00`) |
| `scar_is_delimiter_byte` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Predicado único de delimitador de morfema UTF-8 |
| `scar_top8_cap_margin_f32` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Margem `m_8` top-1 vs top-8 para ganho adaptativo |
| `scar_adaptive_cap_temp_f64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Temperatura adaptativa `T_eff` + derivadas exatas em FP64 |
| `scar_tsallis15_probs_f32` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Projeção `Tsallis-1.5` shift-invariante com fallback uniforme em empate |
| `scar_tsallis15_fy_from_tau_f64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Fórmula exata $L_{\text{FY}}(z, y) \ge 0$ a partir de $\tau^*$ |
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
| `scar_dev_load_ngram_weights` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Carregador sanitizado dos 7 pesos de onda em `HEAD_SCALARS[6..12]` (`2` `.cu`) |
| `scar_dev_extract_causal_window` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Extrator único da janela causal `ByteShockFrontEnd` (`2` `.cu`) |
| `scar_dev_eval_byte_wave_col` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Avaliador de coluna da onda 7-tap + `rep1..3` em FP64 (`2` `.cu`) |
| `scar_dev_eval_morpheme_span_col` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Avaliador de coluna do acumulador de morfema delimitado (`2` `.cu`) |

### Estado 2 — Uso Único (`<= 1` uso direto ou `1` TU local, Alvo de Promoção Definido)
| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `SCAR_F2_FIR_DECAY_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`1×` interno em `scar_core_f2_boundary_step_f32`; promover no 2º uso direto) |
| `SCAR_TSALLIS15_BISECT_ITERS_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`28` iterações; `1×` em `msl_tsallis15_bisect_tau_generic`) |
| `SCAR_TSALLIS15_BISECT_ITERS_F64` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`36` iterações; `1×` em `scar_dev_coop_tsallis15_bisect_f64`) |
| `SCAR_TSALLIS15_BISECT_ITERS_EVAL` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`52` iterações; `1×` em `scar_tsallis15_fenchel_young_loss_f64`) |
| `scar_core_tsallis15_hi_f32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`1×` em `scar_infer_shaders.metal`; promover no 2º uso direto) |
| `scar_core_adaptive_cap_temp_f32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`1×` em `scar_infer_shaders.metal`; promover no 2º uso direto) |
| `scar_head_scalar_default_v9` | `native/include/scar_model_layout.h` | Já em `scar_model_layout.h` (`1×` em `scar_container.c`; promover no 2º construtor v9) |
| `scar_validate_exec_thresholds_strict` | `native/include/scar_model_layout.h` | Já em `scar_model_layout.h` (`1×` consumidor de produção em `uvv_titan_engine.cu` + `Gate 19h`; promover no 2º consumidor de produção) |
| `scar_score_span_tsallis15_salience` | `native/src/corpus/scar_corpus_ppmi.c` | `native/include/scar_math_2e.h` (se GPU/Metal passar a pontuar saliência de janela) |
| `scar_shard_draw_one_window` | `native/src/corpus/scar_corpus_ppmi.c` | `native/include/scar_codec_internal.h` (se outro sampler de shard surgir) |

### Estado 3 — Dívida DRY Aberta
- **0 itens.**

---

## Categoria C — `SCache` $\mathcal{O}(1)$, `Chunkwise WY`, `Biorthogonal`, Projetores & `Ghost-Jump`

### Estado 1 — Canônico Compartilhado (Reuso Obrigatório, Zero Bypass)
| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `SCAR_WY_DECAY_SLOPE_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Inclinação `0.02f` da retenção `Chunkwise WY` |
| `SCAR_WY_GAMMA_MIN_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso `0.5f` de retenção `Chunkwise WY` |
| `SCAR_WY_GAMMA_MAX_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `2.0f` de retenção `Chunkwise WY` |
| `SCAR_WY_BETA_SPAN_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Amplitude `0.85f` de escrita `beta` do `Chunkwise WY` |
| `SCAR_KEY_1HOP_CUR_W_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Peso `0.72f` da chave atual no binding 1-hop causal |
| `SCAR_KEY_1HOP_PREV_W_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Peso `0.28f` da chave anterior rotacionada no binding 1-hop |
| `SCAR_KEY_1HOP_ROLL_SHIFT` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Deslocamento `7u` da chave anterior no binding 1-hop |
| `SCAR_RING_KAPPA_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Horizonte `0.20f` do anel deslizante de calota esférica |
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
| `SCAR_BIORTH_KAPPA_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Horizonte `0.15f` do portão da roda dupla biortogonal |
| `SCAR_BIORTH_HGATE_GAIN_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Ganho `2.0f` do portão da roda dupla biortogonal |
| `SCAR_BIORTH_DUAL_CLAMP_MAX_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `1.5f` de coeficiente dual biortogonal |
| `SCAR_CTRL_PROMPT_START_U8` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Byte de controle `0x02u` de início de prompt (`Tri-Compass`) |
| `SCAR_CTRL_PROMPT_END_U8` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Byte de controle `0x03u` de fim de prompt (`Tri-Compass`) |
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
| `SCAR_GHOST_LOOP_KAPPA_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Horizonte `0.35f` anti-loop cosseno de estado no `Ghost-Jump` |
| `SCAR_GHOST_TOK_REP_KAPPA_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Horizonte `0.50f` anti-repetição semântica de byte no `Ghost-Jump` |
| `SCAR_GHOST_TOK_REP_WIN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Janela `8u` de histórico recente anti-loop no `Ghost-Jump` |
| `SCAR_GHOST_VAL_POLE_W_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Peso `0.25f` de alinhamento com `VALUE_POLE` no `Ghost-Jump` |
| `scar_core_wy_gamma_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Retenção $\text{clamp}(1.0 - 0.02\,\beta,\, 0.5,\, 2.0)$ do `Chunkwise WY` |
| `scar_core_wy_beta_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Taxa de escrita $\beta$ modulada por surpresa |
| `scar_core_wy_bus_channel` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Mapeamento canônico `(g, s) -> canal` no barramento `d_bus` |
| `scar_core_biorth_hgate_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Portão de horizonte da roda dupla biortogonal |
| `scar_core_biorth_clamp_dual_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Clamp seguro de coeficiente dual biortogonal |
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
| `SCAR_SCACHE_COS_INIT_F32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Sentinela `-2.0f` estritamente abaixo do cosseno `[-1, 1]` para inicialização determinística `max_cos` (`5×` em `.cuh`/`.cu`) |
| `scar_dev_unit_proj_grad_f32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Pullback tangente unitário `((g - dot_gu * u) * inv_n)` FP64->FP32 (`10×` em `Behrens–Scharf`/1-hop/`Tri-Compass`/`h_origin` bwd) |
| `scar_dev_mat8_dot128_f64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Produto interno cooperativo 128T de 8 linhas em `.shared` puro (`2` barreiras vs `16`; `Behrens–Scharf` fwd + `GoldenSlice` fwd/bwd, `4×` em `.cuh`/`.cu`) |
| `scar_dev_mat8_sub_elem_f64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Subtração elemento-a-elemento de projeção rank-8 `base - sum_k coeff8[k] * mat8[k, d]` (`8×` em `.cuh`/`.cu`) |
| `scar_dev_coop128_reduce_sum8_f64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Redução cooperativa simultânea `8`-canais FP64 em `.shared` puro (`2` barreiras vs `16`; `mat8_dot128` + `Behrens–Scharf` bwd + `Tri-Compass` bwd, `5×` em `.cuh`/`.cu`) |
| `scar_dev_find_batch_for_pulse` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Busca binária upper-bound `p -> b` em `d_pulse_offsets` imune a batches vazios/offsets negativos e fail-closed `B` (`5×` em `scache_uscar_rrr.cu`) |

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
| `scar_wy_clamp_chunk_size` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (clamp `1..64` de `wy_chunk_size` compartilhado host/device `fwd`/`bwd`, `3×` local em `scache_uscar_rrr.cu`) |
| `scar_dev_wy_solve_u_warp` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (se outro `.cu` precisar de `Chunkwise WY`) |
| `scar_dev_wy_load_tile16` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (carregador cooperativo 128T `16`-col em `s_tile[64][17]`, `2×` local em `scache_uscar_rrr.cu`) |
| `scar_dev_wy_wmma_load_va_row2` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (carregador global `va[2]` row-major `16x64x16` WY Dekker-WMMA, `4×` local em `scache_uscar_rrr.cu`) |
| `scar_dev_wy_wmma_load_va_col2` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (carregador global `va[2]` col-major `16x64x16` WY Dekker-WMMA, `2×` local em `scache_uscar_rrr.cu`) |
| `scar_dev_wy_wmma_load_vb_row8` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (carregador global `vb[8]` row-major `16x64x16` WY Dekker-WMMA, `7×` local em `scache_uscar_rrr.cu`) |
| `scar_dev_wy_wmma_load_vb_col8` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (carregador global `vb[8]` col-major `16x64x16` WY Dekker-WMMA, `3×` local em `scache_uscar_rrr.cu`) |
| `scar_dev_wy_handoff_tri_to_acc8` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (handoff `(r_lo, col16) -> (s_loc, c_sub)` via `s_m16` no Phase 3A WY, `2×` local em `scache_uscar_rrr.cu`) |
| `scar_dev_wy_decode_tri_pair` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (decodificador triangular `<StrictLower>` de índices `(row, col)`, `2×` local em `scache_uscar_rrr.cu`) |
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
| `scar_sc2_uscar_slot_obs_cos` | `native/src/c99/scar_scientific_scache_proj.c` | `native/include/scar_codec_internal.h` (se recall parcial mascarado `.uscar v2` for usado fora do módulo científico) |
| `scar_lean_wy_advance_chunk_f32` | `native/src/c99/scar_lean_cpu.c` | `native/include/scar_operator_core.h` (avanço de chunk `Chunkwise WY` para checkpointing $\mathcal{O}(1)$ 12-slots, local em `scar_lean_cpu.c`) |

### Estado 3 — Dívida DRY Aberta
- **0 itens.**

---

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
| `SCAR_QUANT_SCALE_MIN_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso `1e-35f` de escala válida no quantizador Block-64 (`C99/CUDA/MSL`) |
| `SCAR_QUANT_PRESCALE_LO_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limiar inferior `1e-28f` de pré-escala `2^E` no quantizador Block-64 |
| `SCAR_QUANT_PRESCALE_HI_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limiar superior `1e28f` de pré-escala `2^E` no quantizador Block-64 |
| `SCAR_QUANT_D4_AMAX_F64_THRESH_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limiar superior `256.0f` de guarda anti-overflow FP64/2^E na busca `D4 VQ4` |
| `SCAR_QUANT_D4_AMIN_F64_THRESH_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limiar inferior `1e-12f` de guarda anti-underflow/FTZ FP64/2^E na busca `D4 VQ4` |
| `SCAR_QUANT_D4_PEAK_DIV_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Divisor de pico `2.15f` para candidatos/escala `D4 VQ4` (`2×` em `scar_core_quant_{build_cands3,init_scale_f32}`) |
| `SCAR_QUANT_D4_RMS_GAIN_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Ganho RMS `1.10f` para candidatos/escala `D4 VQ4` (`3×`: `scar_core_quant_{build_cands3,init_scale_f32}` + `scar_scientific_2d.c`) |
| `SCAR_QUANT_D4_MAXZ_DIV_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Divisor `3.67695526f` de pico máximo para `D4 VQ4` (`2×` em `scar_core_quant_{build_cands3,init_scale_f32}`) |
| `scar_core_conway_sloane_encode_vec8` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Decodificador $O(8)$ Conway–Sloane `Gosset E8` fonte única (`C99/CUDA/MSL`) |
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
| `SCAR_MOS_EXPAND_ACTIVE_KAPPA` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Horizonte `0.15f` ativo em novos macro-ciclos na expansão isométrica `MoS` |
| `SCAR_MOS_KG_KAPPA_UPD_LO` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Piso `-0.10f` de atualização de `kappa` no `MoS` |
| `SCAR_MOS_KG_KAPPA_UPD_HI` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Teto `0.85f` de atualização de `kappa` no `MoS` |
| `SCAR_MOS_KG_GAMMA_UPD_LO` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Piso `0.02f` de atualização de `gamma` no `MoS` |
| `SCAR_MOS_KG_GAMMA_UPD_HI` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Teto `2.50f` de atualização de `gamma` no `MoS` |
| `SCAR_MOS_KG_GRAD_CLAMP` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Clamp `2.0f` de gradiente de `kappa`/`gamma` no `MoS` |
| `SCAR_MOS_KG_KAPPA_LR_MULT` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Multiplicador `0.15f` de LR para `kappa` do `MoS` |
| `SCAR_MOS_KG_GAMMA_LR_MULT` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Multiplicador `0.25f` de LR para `gamma` do `MoS` |
| `SCAR_MOS_EXPAND_FALLBACK_GAMMA` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Ganho fallback de expansão isométrica de especialistas `MoS` |
| `SCAR_MOS_WAKE_GAMMA_THRESH` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Limiar de despertar de especialista dormente `MoS` |
| `SCAR_MOS_WAKE_TARGET_KAPPA` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Horizonte `kappa` alvo ao despertar especialista `MoS` |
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
| `SCAR_VORONOI_DELTA_4BIT` | `native/src/cuda/scar_cuda_common.cuh` | CUDA C++20 | Passo diádico `0.0625f` (`2^-4`) de Vernier 4-bit `UVV` |
| `SCAR_VORONOI_DELTA_8BIT` | `native/src/cuda/scar_cuda_common.cuh` | CUDA C++20 | Passo diádico `2^-8` (`16:1`) de Vernier 8-bit `UVV` |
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
| `scar_quant_eval_cand_64` | `native/src/c99/scar_codec_simd.c` | `native/include/scar_codec_internal.h` (avaliador de candidato Block-64 `E8`/`D4` sobre `ScarD4LutSoA`, `4×` local em `scar_codec_simd.c`) |
| `scar_lean_project_v1_nullspace_block64` | `native/src/c99/scar_lean_cpu.c` | `native/include/scar_operator_core.h` (se outro treinador C99 projetar gradientes no subespaço nulo `V1` Block-64) |
| `scar_lean_update_c1_ternary_elem_i8` | `native/src/c99/scar_lean_cpu.c` | `native/include/scar_operator_core.h` (se outro treinador C99 atualizar cicatrizes ternárias $C^1$ com momento INT8) |
| `scar_lean_quant_sym_i8_row` | `native/src/c99/scar_lean_cpu.c` | `native/include/scar_operator_core.h` (quantizador simétrico INT8 `[-127, +127]` de momento em `scar_lean_cpu.c`, `4×` local) |

### Estado 3 — Dívida DRY Aberta
- **0 itens.**

---

## Categoria E — Structs ABI GPU, Reduções Cooperativas (`CUDA`) & Templates (`Apple Metal MSL`)

### Estado 1 — Canônico Compartilhado (Reuso Obrigatório, Zero Bypass)
| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `ScarGpuIndirectArgs` | `native/include/scar_gpu_abi_structs.inc` | ObjC++ / MSL | Despacho indireto GPU (`12B`, `static_assert`) |
| `ScarGpuFrontendParams` | `native/include/scar_gpu_abi_structs.inc` | ObjC++ / MSL | ABI Frontend + `F2 CSR` (`48B`) |
| `ScarGpuGemmParams` | `native/include/scar_gpu_abi_structs.inc` | ObjC++ / MSL | ABI GEMM `E8+Ternário` (`32B`) |
| `ScarGpuBusParams` | `native/include/scar_gpu_abi_structs.inc` | ObjC++ / MSL | ABI `SCache` + `WY` + `Biorth` (`96B`) |
| `ScarGpuFlowPrepParams` | `native/include/scar_gpu_abi_structs.inc` | ObjC++ / MSL | ABI preparação de condicionamento de fluxo (`32B`) |
| `ScarGpuCayleyMosParams` | `native/include/scar_gpu_abi_structs.inc` | ObjC++ / MSL | ABI `Cayley–Woodbury + MoS` (`48B`) |
| `ScarGpuMixerParams` | `native/include/scar_gpu_abi_structs.inc` | ObjC++ / MSL | ABI `BlockCayley` harmonic mixer (`16B`) |
| `ScarGpuHeadParams` | `native/include/scar_gpu_abi_structs.inc` | ObjC++ / MSL | ABI `SphericalCapSimplexHead` (`32B`) |
| `ScarGpuPoint3DParams` | `native/include/scar_gpu_abi_structs.inc` | ObjC++ / MSL | ABI `PointScarFlow 3D` (`32B`) |
| `ScarGpuUscarQueryParams` | `native/include/scar_gpu_abi_structs.inc` | ObjC++ / MSL | ABI consulta $\mathcal{O}(1)$ `.uscar v2` (`32B`) |
| `ScarGpuGjCayleyParams` | `native/include/scar_gpu_abi_structs.inc` | ObjC++ / MSL | ABI `Cayley` no `Ghost-Jump` (`32B`) |
| `ScarGpuGhostJumpParams` | `native/include/scar_gpu_abi_structs.inc` | ObjC++ / MSL | ABI `VirtualGhostJumpDelta` (`112B`) |
| `ScarGpuUScarBucketDir` | `native/include/scar_gpu_abi_structs.inc` | C11 / ObjC++ / CUDA / MSL | Diretório único de bucket `.uscar v2` (`64B`, typedef `UScarBucketDirEntry`) |
| `ScarGpuUScarMeta` | `native/include/scar_gpu_abi_structs.inc` | C11 / ObjC++ / CUDA / MSL | Metadado único de cartucho `.uscar v2` (`64B`, typedef `UScarCartridgeMeta`) |
| `ScarGpuSci2DGatherParams` | `native/include/scar_gpu_abi_structs.inc` | C11 / ObjC++ / CUDA / MSL | ABI gather $\mathcal{O}(1)$ `SC2DSCAR v2` (`96B`) |
| `ScarGpuSci2DQuantParams` | `native/include/scar_gpu_abi_structs.inc` | C11 / ObjC++ / CUDA / MSL | ABI batch Block-64 quantize `SC2DSCAR v2` (`32B`) |
| `ScarGpuSci2DEncPrepParams` | `native/include/scar_gpu_abi_structs.inc` | C11 / ObjC++ / CUDA / MSL | ABI preparação/Ruiz/pad64 de encode `SC2DSCAR v2` (`32B`, `Metal` + `CUDA`) |
| `ScarGpuSci2DEncRecParams` | `native/include/scar_gpu_abi_structs.inc` | C11 / ObjC++ / CUDA / MSL | ABI reconstrução `rec_bits` para spikes CSR de encode `SC2DSCAR v2` (`32B`, `Metal` + `CUDA`) |
| `ScarGpuNdGramParams` | `native/include/scar_gpu_abi_structs.inc` | C11 / ObjC++ / CUDA / MSL | ABI Gram espectral 3D `SCARNDv1` (`32B`, `Metal` + `CUDA`) |
| `ScarGpuNdSynthParams` | `native/include/scar_gpu_abi_structs.inc` | C11 / ObjC++ / CUDA / MSL | ABI síntese 3D Tucker & spikes3d `SCARNDv1` (`32B`) |
| `ScarGpuNdProjParams` | `native/include/scar_gpu_abi_structs.inc` | C11 / ObjC++ / CUDA / MSL | ABI projeção espectral Tucker 3D `SCARNDv1` (`16B`) |
| `ScarGpuNd3DSpike` | `native/include/scar_gpu_abi_structs.inc` | C11 / ObjC++ / CUDA / MSL | Registro único de spike 3D (`8B`, `flat_idx` + `exact_bits`) em `SCARNDv1` (Metal + CUDA) |
| `ScarGpuZarrPatchEntryU64` | `native/include/scar_gpu_abi_structs.inc` | C11 / ObjC++ / CUDA / MSL | Registro único de patch exato 64-bit (`16B`, typedef `ScarZarrPatchEntryU64`) em `SZR6 v2` (C99 + Metal + CUDA) |
| `ScarZarrPatchEntryU64` | `native/include/scar_scientific_codec.h` | C11 / C++20 / CUDA | Typedef canônico para `ScarGpuZarrPatchEntryU64` (`16B`, zero struct privada em C99) |
| `ScarGpuSzr6UnpackParams` | `native/include/scar_gpu_abi_structs.inc` | C11 / ObjC++ / CUDA / MSL | ABI unpack 14-dtype & patches `SZR6 v2` (`32B`) |
| `ScarGpuObliqueProjParams` | `native/include/scar_gpu_abi_structs.inc` | ObjC++ / MSL | ABI projetor oblíquo `Behrens–Scharf` em GPU (`16B`) |
| `SCAR_CUDA_CHECK` | `native/src/cuda/scar_cuda_common.cuh` | CUDA Host | Checagem fail-closed de `cudaError_t` com diagnóstico |
| `SCAR_CUDA_ATOMIC_GRAD_CAP_FRAC_MED_F64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Fração `0.05` de guarda anti-overflow de `atomicAdd` (`3×` em 2 `.cu`) |
| `SCAR_CUDA_ATOMIC_GRAD_CAP_FRAC_HI_F64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Fração `0.25` de guarda anti-overflow de `atomicAdd` (`4×` em 3 `.cu`) |
| `scar_dev_atomic_grad_cap_f64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Teto fail-closed `frac * FLT_MAX / denom` para gradientes atômicos (`20×` em 5 `.cu`) |
| `SCAR_FULL_WARP_MASK` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Máscara `0xFFFFFFFFu` de warp completo em shuffles |
| `scar_cuda_malloc_async` | `native/src/cuda/scar_cuda_common.cuh` | CUDA Host | Alocação VRAM stream-ordered `cudaMallocAsync` com fallback seguro |
| `scar_cuda_free_async` | `native/src/cuda/scar_cuda_common.cuh` | CUDA Host | Liberação VRAM stream-ordered `cudaFreeAsync` com nulificação |
| `scar_dev_sanitize` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Sanitização FP32 device (`NaN -> 0.0f`, `±Inf -> ±FLT_MAX`) |
| `scar_dev_clamp_finite` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Clamp finito `[lo, hi]` em device (fail-closed em `NaN`) |
| `scar_dev_clamp_f64_to_f32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Clamp FP64 -> FP32 finito `[-FLT_MAX, +FLT_MAX]` em device |
| `scar_dev_scale_2step` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Escalonamento `2^E` em 2 passos imune a overflow/FTZ |
| `scar_warp_reduce_sum` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Redução warp-level soma FP32 via `__shfl_xor_sync` |
| `scar_warp_reduce_sum_f64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Redução warp-level soma FP64 via `__shfl_xor_sync` |
| `scar_warp_reduce_max` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Redução warp-level máximo `fmaxf` FP32 via `__shfl_xor_sync` |
| `scar_warp_reduce_max_i32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Redução warp-level máximo `int` via `__shfl_xor_sync` (expoentes ancorados Dekker-WMMA) |
| `scar_warp_reduce_max_f64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Redução warp-level máximo `fmax` FP64 (`NaN`-seguro) via `__shfl_xor_sync` |
| `scar_dev_fwht64_2stage_smem` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Transformada `FWHT-64` 2-estágios sobre buffer `smem64[64]` fornecido pelo chamador (`28×` em 3 `.cu`) |
| `scar_dev_coop128_reduce_sum_f64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Redução cooperativa 128T soma FP64 em `.shared` puro (`0` `sd_red*`) |
| `scar_dev_coop128_reduce_amax_f64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Redução cooperativa 128T `\|max\|` FP64 em `.shared` puro |
| `scar_dev_coop128_reduce_sum_f32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Redução cooperativa 128T soma FP32 em `.shared` puro |
| `scar_dev_coop128_reduce_amax_f32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Redução cooperativa 128T `\|max\|` FP32 em `.shared` puro |
| `scar_dev_coop64_reduce_sum_f64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Redução cooperativa 64T soma FP64 em `.shared` puro |
| `scar_dev_coop64_reduce_amax_f32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Redução cooperativa 64T `\|max\|` FP32 em `.shared` puro |
| `scar_dev_coop256_reduce_sum_f64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Redução cooperativa 256T soma FP64 em `.shared` puro |
| `scar_dev_coop256_reduce_amax_f32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Redução cooperativa 256T `\|max\|` FP32 em `.shared` puro |
| `scar_dev_coop_argmax_tiebreak_f32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Template cooperativo `<Threads>` `(max_val, min_idx)` `NaN`-seguro em `.shared` puro (`128T` e `256T`) |
| `scar_dev_coop256_argmax_tiebreak_f32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Wrapper 256T de `scar_dev_coop_argmax_tiebreak_f32<256>` em `.shared` puro (`2×` em 2 `.cu`) |
| `scar_dev_coop_tsallis15_bisect_f64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Template cooperativo `<Threads>` de bisseção FP64 $\tau^*$ `Tsallis-1.5` em `.shared` puro (`128T` e `256T`) |
| `scar_dev_safe_cos_from_dots_f64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Cosseno unitário seguro `dp / sqrt(k_norm_sq)` |
| `scar_dev_quant_clamped_rn` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Quantizador RNE clampado para Vernier/momento `UVV` |
| `scar_dev_coop128_mgs2_row_orthonormalize_f32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Ortonormalização cooperativa 128T `MGS2` em `.shared` puro |
| `scar_dev_pow2_clamped_f64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Wrapper CUDA device de `scar_pow2_clamped_f64` (`scale_2step`, `fwd`) |
| `SCAR_DEKKER_FAST_AMAX_LO_F32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Piso `1.0e-3f` da faixa rápida sem reescala `2^E` no split Dekker-WMMA (`2×` em `.cuh` + `scar_scientific_cuda.cu`) |
| `SCAR_DEKKER_FAST_AMAX_HI_F32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Teto `16.0f` da faixa rápida sem reescala `2^E` no split Dekker-WMMA (`3×` em `.cuh` + `scar_scientific_cuda.cu` + `e8_substrate.cu`) |
| `SCAR_DEKKER_FAST_EXP_HI` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Teto relativo `+4` (`2^4 = 16.0f`) do split Dekker-WMMA persistente ancorado |
| `SCAR_DEKKER_EXP_EMPTY_SENTINEL` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Sentinela `-1000` de expoente não-viesado para linhas/warps integralmente zero em Dekker-WMMA ancorado |
| `SCAR_DEKKER_MAX_REANCHORS` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Limite `3u` de re-ancoragens CTA-uniformes para cima por K-loop Dekker-WMMA |
| `SCAR_UVV_EXT_TILE_ROWS_MAX` | `native/src/cuda/scar_cuda_common.cuh` | CUDA C++20 | Teto `1024u` de linhas por tile UVV em arena externa (`e8_substrate.cu` + `uvv_titan_engine.cu`) |
| `SCAR_UVV_SPLITK_MIN_TOKENS` | `native/src/cuda/scar_cuda_common.cuh` | CUDA C++20 | Limiar `4096` de ativação Split-K (`scar_uvv_compute_split_k` + `scar_scientific_cuda.cu`) |
| `scar_uvv_compute_split_k` | `native/src/cuda/scar_cuda_common.cuh` | CUDA C++20 | Particionador Split-K compartilhado por `e8_substrate.cu` (UVV grad) e `scar_scientific_cuda.cu` (Gram tall-skinny) |
| `scar_dev_splitk_chunk_range_u64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Particionamento chunk-alinhado overflow-safe `[k_beg, k_end)` Split-K compartilhado por `e8_substrate.cu` e `scar_scientific_cuda.cu` |
| `scar_dev_f32_unbiased_exp` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Extrator exato de expoente IEEE-754 FP32 em normals e subnormals `[2^-149 .. FLT_MAX]` (`NaN->0`, `+-Inf->127`) |
| `scar_dev_clamp_active_rows` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Clamping unsigned-safe de `d_N_active[0]`/`d_active_rows[0]`/`d_N_p_ptr[0]` contra wrap negativo `>= 0x80000000u` (`16×` em 2 `.cu`: `15×` `e8_substrate.cu`, `1×` `scache_uscar_rrr.cu`) |
| `scar_dev_dekker_check_upward_reanchor` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Detector CTA-uniforme em registradores puros de re-ancoragem para cima (`32x32` 4-warps e base do 8-warps) |
| `scar_dev_dekker_check_upward_reanchor8` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Detector CTA-uniforme 8-warps em registradores puros (`64x64x32` 256T `E8`/`Full`) delegando a `scar_dev_dekker_check_upward_reanchor` |
| `scar_dev_dekker_init_anchor_from_reg` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Inicializador único CTA-uniforme templated `<N, Threads>` via `scar_dev_coop{128,256}_reduce_amax_f32` (`32x32` e `64x64` `E8`/`Full`) |
| `scar_dev_pow2_2step_neg_exp` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Escala `2^(-e)` exata 0-ULP em 2 passos FP32 normais (`scar_cuda_common.cuh` + `e8_substrate.cu`) |
| `scar_dev_dekker_row_scale_2e_anchored` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Política ancorada `2^E` `[2^-18, 16] * 2^base_exp` para Dekker-WMMA persistente (`32x32` e `64x64` `E8`/`Full`) |
| `scar_dev_dekker_pack_pair_u32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Empacotador vetorizado hardware `half2` (`__float22half2_rn` `F2FP`) `(hi2, lo2)` compartilhado por `pack_reg16_impl`, `pack_64x32_slice`, `pack_a64x32_fast_from_reg8` e `uvv_prepack_mat_t` |
| `scar_dev_dekker_join_u16_to_f32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Inverso de `scar_dev_dekker_split_f32_to_u16`: reconstrói `float32` de `(hi16, lo16)` (`7×` em `.cuh` + `e8_substrate.cu`) |
| `scar_dev_store_or_atomic_add_capped_f64_to_f32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Epílogo único Split-K: escrita direta `split_k<=1` ou `atomicAdd` clampado por `part_cap` (`3×` em `e8_substrate.cu`: `ns_gram_part`, `uvv_prepack_write_elem`, `uvv_tile_grad_gemm`) |
| `scar_dev_dekker_pack_reg16_impl` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Template único `<Anchored, Contig16>` sanitizado para `scar_dev_dekker_pack_reg16{_anchored}` |
| `scar_dev_dekker_pack_reg16_anchored` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Empacotador ancorado `32x64` templated `<Contig16>` delegando a `scar_dev_dekker_pack_reg16_impl` |
| `scar_dev_dekker_wmma_acc32x32_flush_persist` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Flush escalado `2^(acc_exp_a+acc_exp_b)` de acumuladores persistentes `32x32` (`re-anchor` + `finalize`) |
| `scar_dev_dekker_wmma_step_32x32_k64_persist_reg` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Passo persistente `32x32x64` ancorado direto de registradores (`e8_substrate.cu` NS Gram + `.cuh`) |
| `ScarDekkerSlice32x64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | União POD `9,216 B` (`h.{hi,lo}[32][72]` / `f_stage[32][65]`) de `ScarDekkerWmmaSmem32x32K64` (`6×` em `.cuh`) |
| `ScarDekkerWmmaSmem32x32K64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Arena SMEM `22.73 KiB` (`23,280 B`) 16B-alinhada para `C[32,32] += A[32,64]@B[32,64]^T` (`19×` em 5 `.cu` TUs) |
| `scar_dev_dekker_row_scale_2e` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Política única fast-normal/extremo `2^E` por linha para empacotadores Dekker-WMMA não-ancorados (`32x32` padrão e `32x64`) |
| `scar_dev_dekker_split_f32_to_u16` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Split `2-Slice FP16 Dekker` `vs -> (hi, lo)` compartilhado por `32x32`, `64x64` e `32x64` |
| `scar_dev_dekker_load_reg16` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Carregamento strided de 16 elementos de `ScarDekkerSlice32x64::f_stage` para `32x32` |
| `scar_dev_dekker_pack_reg16` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Split `2-Slice FP16 Dekker` de `reg16` para SMEM em `ScarDekkerSlice32x64` (`32x32` padrão e `Block-64` precond) |
| `scar_dev_dekker_wmma_mma_32x32_k64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Laço interno `WMMA` `K=64` templated (`<IncludeLL, BExactHalf, SymmetricA>`) compartilhado por `32x32` padrão, persistente e simétrico `A@A^T` |
| `scar_dev_dekker_wmma_flush_32x32_k64_to_acc8` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Flush `32x32x64` exato `2^E` (`<BExactHalf, SymmetricA>`) para `double acc8[8]` (`32x32` padrão, fallback extremo persistente e `Block-64` precond) |
| `scar_dev_dekker_wmma_step_32x32_k64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Passo `2-Slice FP16 Dekker-WMMA` `m16n16k16` warp-uniforme (`<SymmetricA>`, `IncludeLL=true`, `11×` em 3 `.cu`: `frontend_f2_scouts.cu`, `uvv_titan_engine.cu`, `scar_scientific_cuda.cu`) |
| `ScarDekkerWmmaAcc32x32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Acumulador persistente `32x32` `WMMA` + fallback exato `2^E` (`Newton–Schulz`, ternário `ga/gb/proj` e `MoS` `X@A_e^T` em 2 `.cu`) |
| `scar_dev_dekker_wmma_acc32x32_init` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Inicialização CTA-uniforme de `ScarDekkerWmmaAcc32x32` (`6×` chamadas em 2 `.cu`: `e8_substrate.cu`, `cayley_mos_grouped.cu`) |
| `scar_dev_dekker_wmma_step_32x32_k64_persist` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Passo persistente `32x32x64` (`<BExactHalf, SymmetricA>`) com fallback `2^E` (ternário `ga/gb/proj` e `MoS` `X@A_e^T`) |
| `scar_dev_dekker_wmma_acc32x32_finalize` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Finalização epílogo `32x32` (`c_hh + c_mid * 2^-11`) em `acc.acc8` (`6×` chamadas em 2 `.cu`) |
| `SCAR_DEKKER_K32_SMEM_LDM` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Stride SMEM `40` 16B-alinhado para tiles FP16 `K=32` (`64x64` `E8`/`Full`, `32x64` e `e8_substrate.cu`) |
| `SCAR_DEKKER_TILE_64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Largura `64u` do tile `64x64` (`e8_fwd`, `e8_bwd_dxrot`, `uvv_tile_grad`, `uvv_prepack` + `.cuh`) |
| `scar_dev_dekker_wmma_fold_hl_frag` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Fold único `c_hh += c_mid * 2^-11` em fragmentos acumuladores `WMMA` (`32x32`, `64x64` `E8`/`Fast`/`Full` e `32x64`, `10×` em `.cuh` + `e8_substrate.cu`) |
| `scar_dev_zero_tile_64x64_256t` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Zero-fill cooperativo `256T` de patch global `64x64` (`6×`: `step_64x64_e8` `#if`/`#else` + `e8_fwd_prepack`/`e8_bwd_fast`/`uvv_tile_grad_prepack`/`uvv_tile_grad_gemm`) |
| `scar_dev_swizzle_grid2d_group_x` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Swizzle bijetivo 64-bit 2D de grid CTA para reuso L2 (`6×` em `e8_substrate.cu`: `e8_fwd_prepack`, `e8_fwd_ext`, `e8_bwd_fast`, `e8_bwd_ext`, `uvv_tile_grad_prepack`, `uvv_tile_grad_gemm`) |
| `ScarDekkerStage64x64E8` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | União POD `15,360 B` (`ab.{a_hi,a_lo,b_hi}` / `t_tmp[8][16][16]`) compartilhada por `ScarDekkerWmmaSmem64x64K32E8` e `ScarDekkerWmmaSmem64x64K32Fast` (`3×` em `.cuh`) |
| `ScarDekkerWmmaSmem64x64K32E8` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Arena SMEM 2-estágios double-buffered `30.52 KiB` (`31,248 B`) para motor fallback exato `256T` `64x64x32` `E8` (`fwd_ext` + `bwd_ext`) |
| `ScarDekkerWmmaAcc64x64E8` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Acumuladores persistentes `1x2` `WMMA` (`c_hh[2]`, `c_lh[2]`, `32` regs) para fallback exato `64x64x32` `E8` (`fwd_ext` + `bwd_ext`) |
| `scar_dev_dekker_wmma_64x64_e8_init` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Inicialização CTA-uniforme dos acumuladores e estágios `256T` `64x64x32` `E8` (`fwd_ext` + `bwd_ext`) |
| `scar_dev_dekker_pack_a64x32_stage_from_reg8` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Split Dekker `uint4`/`half2` direto registrador->estágio `sm.u.st[stage]` `256T` `64x32` (`4×` em `fwd_ext` + `bwd_ext`) |
| `scar_dev_dekker_wmma_step_64x64_k32_e8` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Passo 2-estágios `256T` `64x64x32` `Dekker-WMMA` (`1` barreira/tile + fallback exato `2^E` em `d_out` + `sm.u.st[cur^1].t_tmp`, `fwd_ext` + `bwd_ext`) |
| `scar_dev_dekker_wmma_64x64_e8_finalize` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Flush 8-warp single-shot em `sm.u.c_acc[64][64]` (`1` barreira) retornando `2^acc_exp_a` (`fwd_ext` + `bwd_ext`) |
| `scar_dev_dekker_wmma_64x64_e8_read_elem_f64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Leitura FP64 fundida de `sm.u.c_acc * acc_scale_d + rare d_out` no epílogo `64x64` (`fwd_ext` + `bwd_ext`) |
| `SCAR_L2_SWIZZLE_GROUP_E8_FWD` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Grupo L2 X-swizzle `8u` para `e8_fwd_prepack` e `e8_fwd_ext` (`2×` em `e8_substrate.cu`) |
| `SCAR_L2_SWIZZLE_GROUP_E8_BWD` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Grupo L2 X-swizzle `4u` para `e8_bwd_fast` e `e8_bwd_ext` (`2×` em `e8_substrate.cu`) |
| `SCAR_L2_SWIZZLE_GROUP_UVV_GRAD` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Grupo L2 X-swizzle `8u` para `uvv_tile_grad_prepack` e `uvv_tile_grad_gemm` (`2×` em `e8_substrate.cu`) |
| `SCAR_DEKKER_FAST_EXP_LO` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Expoente mínimo `-18` (`2^-18`) da faixa rápida 2-slice Dekker (`row_scale_2e_anchored` e `SCAR_UVV_PREPACK_SLICE_RANGE_MAX`) |
| `SCAR_DEKKER_EXP_VALID_FLOOR` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Guarda inferior `-500` distinguindo expoentes FP32 reais de sentinela (`check_upward_reanchor` e `uvv_tile_grad_prepack`) |
| `ScarUvvPrepackLayout` | `native/src/cuda/scar_cuda_common.cuh` | CUDA Host | Layout 64B-alinhado dos sub-buffers pré-empacotados `UVV` (`scar_uvv_compute_prepack_layout`, `scar_uvv_prepack_workspace_floats`, `e8_substrate.cu`) |
| `scar_uvv_compute_prepack_layout` | `native/src/cuda/scar_cuda_common.cuh` | CUDA Host | Calculador *overflow-safe* de offsets 64B-alinhados de `ScarUvvPrepackLayout` (`scar_uvv_prepack_workspace_floats` e `cuda_uvv_step_local_tiled`) |
| `scar_uvv_prepack_workspace_floats` | `native/src/cuda/scar_cuda_common.cuh` | CUDA Host | Dimensionador único em floats da arena pré-empacotada `UVV` (`uvv_titan_engine.cu` e `test_titan_cuda.cu`) |
| `ScarDekkerStage64x64Full` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Estágio POD `20.00 KiB` (`a_hi/a_lo/b_hi/b_lo`) compartilhado por `ScarDekkerWmmaSmem64x64K32Full`, `ScarDekkerWmmaSmem64x64K32FullPrepack` e `scar_dev_dekker_wmma_mma_64x64_k32_full` |
| `scar_dev_dekker_wmma_mma_64x64_k32_full` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Laço interno `1x2` `WMMA` `K=32` Full (`12× HMMA`) compartilhado por `step_64x64_k32_full_presynced` e `scar_uvv_tile_grad_prepack_kernel` |
| `scar_dev_tile64_vec4_aligned` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Predicado fail-closed 16B-alignment + 64-col `LDG.128`/`STG.128` (`scar_dev_prefetch_32x64_swizzled_256t` e `scar_ns_tile32_apply_kernel`) |
| `scar_dev_dekker_wmma_mma_64x64_k32_e8` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Laço interno `1x2` `WMMA` `K=32` para motor `64x64x32` `E8` (`2×` em `.cuh`: `step_64x64_k32_e8` e `fast_step_k32`) |
| `SCAR_E8_ROW_FLAG_ZERO` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Bit `0x01u` de linha nula/inativa em `d_row_flags` (`>= 6×` em `.cuh` + `e8_substrate.cu`) |
| `SCAR_E8_ROW_FLAG_PREPACKED` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Bit `0x02u` de linha pré-empacotada/pré-verificada `2^E` em `d_row_flags` (`3×` usos em `.cuh` + `e8_substrate.cu`) |
| `scar_dev_e8_row_is_zero` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Predicado de linha nula/inativa sobre `d_row_flags` (`> 10×` em `e8_substrate.cu`) |
| `scar_dev_e8_row_is_prepacked` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Predicado de linha octad-packed `(hi8, lo8)` sobre `d_row_flags` (`2×` em `e8_substrate.cu`) |
| `scar_dev_e8_tile64_has_ext` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Verificador CTA-uniforme `256T` (`8 B` SMEM pura) se tile `64`-linhas possui linha `ext` (`4×` em `e8_substrate.cu`) |
| `ScarDekkerWmmaSmem64x64K32Fast` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Arena SMEM `30.00 KiB` (`30,720 B` união `st[2]`/`c_acc`) para motor zero-spill `64x64x32` (`e8_fwd_prepack` + `e8_bwd_fast`) |
| `ScarDekkerWmmaAcc64x64Fast` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Acumulador `1x2` `WMMA` mínimo (`32` regs + `c_f64[16]` `< sm_70`) para motor zero-spill (`e8_fwd_prepack`, `e8_bwd_fast` e `uvv_tile_grad_prepack`) |
| `scar_dev_dekker_wmma_64x64_fast_init` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Inicialização zero-barrier dos fragmentos `1x2` de `ScarDekkerWmmaAcc64x64Fast` (`e8_fwd_prepack`, `e8_bwd_fast` e `uvv_tile_grad_prepack`) |
| `scar_dev_dekker_wmma_64x64_fast_step_k32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Passo `K=32` zero-spill `8× HMMA` (+ fallback `sm < 70`) sobre `ScarDekkerWmmaSmem64x64K32Fast` (`e8_fwd_prepack` + `e8_bwd_fast`) |
| `scar_dev_dekker_wmma_64x64_fast_finalize` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Flush epílogo single-shot `1x2` em `sm.u.c_acc[64][64]` (`1` barreira) (`e8_fwd_prepack` + `e8_bwd_fast`) |
| `scar_dev_prefetch_32x64_swizzled_256t` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Prefetch não-bloqueante `256T` `LDG.128` (`float4` alinhado + fallback ragged, zero ALU -> sobreposto ao `HMMA`, `7×` em `uvv_prepack_mat_t` + `uvv_tile_grad`) |
| `scar_dev_store_32x64_swizzled_256t` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Clamp finito + commit `STS.128` XOR-swizzled `c^((k>>3)<<3)` `0`-bank-conflict em `tr[32][64]` (`3×` em `uvv_prepack_stage_k32` + `uvv_tile_grad`) |
| `scar_dev_load_reg8_from_swizzled_32x64_256t` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Leitura transposta `256T` `0`-bank-conflict de `tr[32][64]` XOR-swizzled para `reg8` row-major (`3×` em `uvv_prepack_stage_k32` + `uvv_tile_grad`) |
| `scar_dev_dekker_pack_64x32_slice_from_reg8` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Empacotador `uint4` (`STS.128`) + `half2` `64x32` row-major direto registrador->SMEM (`pack_a64x32_stage` e `pack_ab64x32`) |
| `ScarDekkerWmmaSmem32x64K32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Arena SMEM `22.78 KiB` para `C[32,64] = L[32,32] @ R[32,64]` row-major (`Newton–Schulz apply` e `MoS bwd` `g_a`/`g_x`) |
| `scar_dev_dekker_pack_l32x32_from_reg8` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Empacotador sanitizado `L[32,32]` (empacota `1×` fora do loop de colunas em `Newton–Schulz` e `MoS bwd`) |
| `scar_dev_dekker_pack_r32x64_from_reg16` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Empacotador sanitizado `R[32,64]` coalescido sem transposição (`Newton–Schulz` e `MoS bwd`) |
| `scar_dev_dekker_wmma_exec_32x64_k32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Executor `32x64x32` `Dekker-WMMA` (`<RExactHalf>`) com unscale exato `2^(exp_l+exp_r)` (`e8_substrate.cu` e `cayley_mos_grouped.cu`) |
| `scar_dev_dekker_wmma_fold_hll_frag` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Fold exato `c_hh += c_mid * 2^-11 + c_ll * 2^-22` de fragmentos WMMA (`flush_32x32` e `flush_16x64_exact`, `3×` em `.cuh`) |
| `SCAR_WY_WMMA_K16_LDM` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Stride `24u` (`16+8` halfs = `48 B`) 16B-alinhado e sem conflito de bancos para `ScarDekkerWmma16x64K16` (`13×` em `.cuh`) |
| `ScarDekkerWmma16x64K16` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Arena SMEM `7.78 KiB` (`7,968 B`) 2-Slice FP16 `Dekker-WMMA` `16x64x16` para `Chunkwise WY` (`12×` em `.cuh`/`.cu`) |
| `ScarDekkerWmmaAcc16x64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Acumulador persistente `1x4` `WMMA` (`16x64`) + `acc8[8]` FP64 e âncora dinâmica `2^E` para `Chunkwise WY` (`15×` em `.cuh`/`.cu`) |
| `scar_dev_dekker_wmma_acc16x64_init` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Inicializador de `ScarDekkerWmmaAcc16x64` delegando para `reset_phase` (`11×` em `scache_uscar_rrr.cu`) |
| `scar_dev_dekker_wmma_acc16x64_reset_phase` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Reset de fragmentos/âncoras entre operandos disjuntos preservando `acc8[8]` (`3×` em `.cuh`/`.cu`) |
| `scar_dev_dekker_wmma_acc16x64_flush_persist` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Flush persistente `<ResetFragments>` de `ScarDekkerWmmaAcc16x64` com unscale exato `2^(ea+eb)` (`5×` em `.cuh`) |
| `scar_dev_dekker_wmma_step_16x64_k16_with_packed_a` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Passo `16x64x16` reutilizando `A` já empacotado com fallback exato `2^E` FP64 em extremos (`4×` em `.cuh`) |
| `scar_dev_dekker_wmma_step_16x64_k16_persist` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Passo `16x64x16` `<DualB>` empacotando `A` uma única vez para `1` ou `2` operandos `B` (`9×` em `scache_uscar_rrr.cu`) |
| `scar_dev_dekker_wmma_acc16x64_finalize` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Finalizador de `ScarDekkerWmmaAcc16x64` (`13×` em `scache_uscar_rrr.cu`) |
| `scar_dev_apply_rational_c1_ternary_row_common` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Atualizador ternário $C^1$ unificado `<64>` (`E8`) & `<128>` (`MoS`) |
| `ScarCudaArenaBuilder` | `native/src/cuda/scar_cuda_common.cuh` | CUDA Host | Construtor 64B-alinhado *overflow-safe* para arenas VRAM/pinned |
| `scar_cuda_env_flag_cached` | `native/src/cuda/scar_cuda_common.cuh` | CUDA Host | Leitura atômica em cache de flags `getenv` (`SCAR_CUDA_*`) |
| `scar_cuda_ptr_is_device_aligned` | `native/src/cuda/scar_cuda_common.cuh` | CUDA Host | Validador UVA + alinhamento potência-de-2 Zero-Sync fail-closed (`43×`: `42× scar_scientific_cuda.cu` + `1× e8_substrate.cu`) |
| `scar_cuda_grid1d_cap` | `native/src/cuda/scar_cuda_common.cuh` | CUDA Host | Teto de grid 1D `<= 65535` para grid-stride loops CUDA (`14×`: `13× scar_scientific_cuda.cu` + `1× e8_substrate.cu`) |
| `scar_metal_load_library_common` | `native/src/metal/scar_metal_loader.h` | Apple Metal ObjC++ | Carregador AOT `.metallib` único com fallback JIT `MTLMathModeSafe` |
| `scar_metal_make_pso_common` | `native/src/metal/scar_metal_loader.h` | Apple Metal ObjC++ | Construtor único de `MTLComputePipelineState` compartilhado por `scar_metal_infer.mm` (`23×`) e `scar_scientific_metal.mm` (`1×` loop) |
| `msl_frexp_ieee_bits` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Extração bit-exata de expoente `2^E` em MSL (`25×`) |
| `msl_fwht64_simd32_norm` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | `FWHT-64` 32-lane SIMD normalizada prescale-safe (`4×`) |
| `msl_tg_reduce_sum` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Redução threadgroup soma FP32 (`30×`) |
| `msl_num_simdgroups` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Contador único `max(tg_size >> 5u, 1u)` de SIMD groups ativos por threadgroup (`6×` em MSL) |
| `SCAR_MSL_E8_LUT_H4_STRIDE` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Stride coprimo `3u` de `s_lut_h4[256*3]` 0-ULP `half4` em `k_e8_fwht64_ternary_gemm` (`7×` em MSL) |
| `SCAR_MSL_MOS_CHUNK_SIMDS` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Largura `8u` (`SCAR_GPU_1D_BLOCK_256 >> 5u`) do buffer `s_mos_chunk_g` de roteamento paralelo `MoS` (`2×` em MSL) |
| `SCAR_MSL_CAYLEY_UV_TILE_C` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Largura `128u` do tile SRAM `U/V` em `s_cond_ab[4096]` no `k_cayley_mos_schur_strang_indirect` (`11×` em MSL) |
| `msl_tg_reduce_max` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Redução threadgroup máximo FP32 (`24×`) |
| `msl_tg_reduce_min_uint` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Redução threadgroup mínimo `uint` para desempate/limites determinísticos (`6×`) |
| `msl_tg_reduce_max_uint` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Redução threadgroup máximo `uint` 100% FTZ-imune para bit-max IEEE-754 (`6×`) |
| `msl_tg_reduce_sum_dd` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Redução threadgroup soma *double-float* 48-bit (`7×`) |
| `msl_unit_row_2e_generic` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Template único de normalização `2^E` (`_tg` e `_dev`) |
| `msl_safe_state_cos_serial` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Cosseno serial `2^E`-seguro em MSL (`6×`) |
| `msl_safe_state_dot_serial` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Produto interno serial `2^E`-seguro em MSL (`6×`) |
| `msl_safe_state_cos_dev` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Cosseno seguro `2^E` cooperativo em memória device (`2×` em MSL) |
| `msl_zero_preserving_sat_generic` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Template único de saturação zero-preserving (`_tg` e `_dev`) |
| `msl_sanitize_state_unit_vec_dev` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Sanitização condicional de estado unitário em device (`3×`) |
| `msl_tsallis15_bisect_tau_generic` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Template único de bisseção $\tau^*$ `Tsallis-1.5` (`_tg` e `_dev`) |
| `msl_tsallis15_probs_generic` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Template único `Tsallis-1.5` (`_tg` e `_dev`) |
| `msl_apply_cap_gain_and_zmax_dev` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Ganho adaptativo `cap_gain` (`m_8`) + `zmax` em device (`2×`) |
| `msl_goldenslice_project_generic` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Template único de projeção `GoldenSlice` `I - U_lang^T U_lang` (`3×`) |
| `msl_frontend_wave_rep_morpheme_generic` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Template único `ByteShockFrontEnd` 7-tap + `rep1..3` + morfema (`3×`) |
| `msl_reflex_score_and_surprise_generic` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Template único de surpresa reflexa `Tsallis-1.5` (`V<=2048` SRAM e `V>2048` device, `2×`) |
| `msl_behrens_scharf_clean_qk_generic` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Template único de limpeza oblíqua `Behrens–Scharf` em `Q/K` (`2×`) |
| `msl_proper_time_so2_rotate_block64_dev` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Rotação planar `SO(2)` Block-64 de tempo próprio em device (`2×`) |
| `msl_tricompass_build_dev` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Construtor único de entrada `Tri-Compass` + update `h_prev` (`2×`) |
| `msl_pack_flow_cond_dev` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Empacotador único `[h_cond \| bus_p \| tau4? \| 0]` (`3×`) |
| `msl_biorth_chol_trsm_generic` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Template único TRSM Cholesky biortogonal (`_tg` e `_dev`, `2×`) |
| `msl_uscar_v2_query_row_o1` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Template único de consulta `.uscar v2` (`SCache` e `Ghost-Jump`, `2×`) |
| `msl_scache_ring_biorth_readout_generic` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Template único de leitura `SlidingRing + BiorthogonalDualWheel` (`SCache` e `Ghost-Jump`, `2×`) |
| `msl_schur_solve_tile16` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Solver Schur `2x2` + fallback `2r x 2r` para `Cayley–Woodbury` (`2×`) |
| `msl_eval_uv_factor` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Avaliador on-the-fly de fatores `(U, V)` base + `MoS` 2-bit (`4×`) |
| `msl_compute_uv_2e_scales_tg` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Normalizador `2^E` de colunas geradoras `(U, V)` em MSL (`2×`) |
| `msl_sci2d_decode_one_block64` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Decodificador único de bloco-64 `SC2DSCAR v2` compartilhado por `gather` e `decode` (`2×`) |
| `msl_sci2d_quant_write_zero_blk` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Emissor unificado de bloco-zero / Gate G0 em `msl_sci2d_quantize_blocks_impl` (`2×`) |
| `MslQuantLutSmem` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Arena SRAM templated `<UseE8>` (`e8_h[256][8]` `4 KiB` vs `d4[256][4]+hn2` `5 KiB`) carregada 1×/TG (`3×`) |
| `MslQuantSmem` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Arena TG persistente templated `<UseE8>` de `msl_sci2d_quantize_blocks_impl` (`3×`) |
| `msl_sci2d_quantize_blocks_impl` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Template único grid-stride persistente Block-64 `<UseE8>` para kernels D4 e E8 (`2×`) |
| `SCAR_MSL_RUIZ_KEY_EXP_BIAS` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Bias `1024` da chave monotônica 32-bit Ruiz 600-décadas (`2×` em MSL: `pass2_amax` + `pass2_finalize`) |
| `SCAR_MSL_RUIZ_KEY_MANT_BITS` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Largura `21u` de mantissa da chave monotônica 32-bit Ruiz (`2×` em MSL: `pass2_amax` + `pass2_finalize`) |
| `SCAR_MSL_RUIZ_KEY_F32_SHIFT` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Shift `2u` FP32->21b da chave monotônica 32-bit Ruiz (`2×` em MSL: `pass2_amax` + `pass2_finalize`) |
| `msl_ruiz_equilibrate_from_exp_mant` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Equilibrador único Ruiz `2^E + FP16` + deadband `[0.25, 4.0]` em MSL (`3×`: `pass1` + `pass2_finalize`) |
| `msl_oblique_is_fast_range` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Guarda única de faixa rápida 48-bit DD vs exata `MslDdExp` no projetor oblíquo (`2×`: tiled-32 & fallback) |
| `msl_oblique_scan_basis_local` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Varredura cooperativa de faixa dinâmica `(u_tilde_j, u_j)` do projetor oblíquo (`2×`: tiled-32 & fallback) |
| `msl_oblique_pass2_elem_fast` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Epílogo Pass-2 48-bit DD templated `<CoeffStride>` do projetor oblíquo (`2×`: tiled-32 & fallback) |
| `msl_oblique_pass2_elem_dd_exp` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Epílogo Pass-2 `MslDdExp` templated `<CoeffStride>` do projetor oblíquo (`2×`: tiled-32 & fallback) |
| `MslObliqueTiledSmem` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Arena TG SRAM templated `<MaxR>` (`r16` `7.69 KiB` / `r64` `22.69 KiB`) do projetor oblíquo (`3×`) |
| `msl_oblique_proj_apply_tiled32_impl` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Template único 32-frame coalescido do projetor oblíquo em MSL (`r16` e `r64`, `2×`) |

### Estado 2 — Uso Único (`<= 1` uso direto ou `1` TU local, Alvo de Promoção Definido)
| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `SCAR_CUDA_ATOMIC_GRAD_CAP_FRAC_F64` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`1×` interno em `scar_dev_atomic_grad_cap_f64`; promover para Estado 1 no 2º uso direto) |
| `SCAR_UVV_SPLITK_MAX_PARTS` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`2×` interno em `scar_uvv_compute_split_k`; promover no 2º uso direto) |
| `SCAR_UVV_SPLITK_TARGET_CTAS` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`2×` interno em `scar_uvv_compute_split_k`; promover no 2º uso direto) |
| `SCAR_UVV_SPLITK_MIN_TOKENS_PER_PART` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`1×` em `scar_uvv_compute_split_k`; promover no 2º uso direto) |
| `SCAR_NS_SPLITK_MIN_DIM` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`1024`, dimensão mínima `D` para ativar Split-K no Gram `Newton–Schulz`, `1×` em `scar_cuda_launch_ns_tile32_steps`) |
| `SCAR_NS_SPLITK_MAX_TILES` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`64`, teto de tiles `32`-linhas para Split-K `Newton–Schulz`, `1×` em `scar_cuda_launch_ns_tile32_steps`) |
| `SCAR_NS_SPLITK_TARGET_CTAS` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`128`, meta de CTAs em `A100/H100` para Split-K `Newton–Schulz`, `1×` em `scar_cuda_launch_ns_tile32_steps`) |
| `SCAR_NS_SPLITK_MIN_DIM_PER_PART` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`256`, colunas mínimas por partição Split-K `Newton–Schulz`, `1×` em `scar_cuda_launch_ns_tile32_steps`) |
| `SCAR_NS_SPLITK_MAX_PARTS` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`4`, teto de partições `gridDim.y` Split-K `Newton–Schulz`, `1×` em `scar_cuda_launch_ns_tile32_steps`) |
| `SCAR_UVV_PREPACK_SLICE_RANGE_MAX` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`2^18 = 262144.0` derivado de `SCAR_DEKKER_FAST_EXP_LO`, `1×` em `scar_uvv_prepack_mat_t_kernel`) |
| `ScarDekkerWmmaSmem64x64K32FullPrepack` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`40.25 KiB` 2-estágios double-buffered para `scar_uvv_tile_grad_prepack_kernel`, `1×` consumidor) |
| `SCAR_DEKKER_ANCHOR_ZERO_LO` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`-4`, `1×` interno em `scar_dev_dekker_snap_anchor_exp`; promover no 2º uso direto) |
| `SCAR_DEKKER_ANCHOR_ZERO_HI` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`2`, `1×` interno em `scar_dev_dekker_snap_anchor_exp`; promover no 2º uso direto) |
| `scar_dev_dekker_snap_anchor_exp` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`1×` interno em `scar_dev_dekker_init_anchor_from_reg`; política zero-snap `[-4, +2] -> 0`) |
| `scar_warp_reduce_sum_u32` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`1×` consumidor `scar_dev_warp0_accum_flips` em `e8_substrate.cu`; promover no 2º consumidor) |
| `SCAR_UVV_EXT_WIDE_I_THRESH` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`6144u`, limiar `max_plastic_I` para arena UVV de `1024` linhas cobrindo Giant `I=4608`, `1×` em `uvv_titan_engine.cu`) |
| `SCAR_UVV_EXT_TILE_ROWS_WIDE_I` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`512u`, teto fallback de linhas por tile UVV quando `max_plastic_I > SCAR_UVV_EXT_WIDE_I_THRESH`, `1×` em `uvv_titan_engine.cu`) |
| `scar_dev_dekker_wmma_64x64_full_init` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`1×` consumidor `scar_uvv_tile_grad_gemm_kernel`; promover no 2º GEMM Full `64x64`) |
| `scar_dev_dekker_wmma_ext_64x64_k32_full_1x1` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`1×` interno em `scar_dev_dekker_wmma_step_64x64_k32_full_presynced`; fallback baixo-registrador `1×1`) |
| `scar_dev_dekker_wmma_merge_64x64_to_cacc` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`3×` interno no motor Full `64x64`, `1×` kernel consumidor `scar_uvv_tile_grad_gemm_kernel`) |
| `scar_dev_dekker_wmma_ext_64x64_k32_e8_1x1` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`1×` interno no fallback `2^E` de `scar_dev_dekker_wmma_step_64x64_k32_e8`) |
| `scar_dev_dekker_wmma_merge_64x64_e8_to_global` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`1×` interno no re-anchor de `scar_dev_dekker_wmma_step_64x64_k32_e8`) |
| `scar_dev_atomic_add_sat_f64_to_f32` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`atomicCAS` saturante FP64->FP32 preservando `[-FLT_MAX, +FLT_MAX]` exato, `1×` consumidor `d_dbeta_out` em `scache_uscar_rrr.cu`) |
| `ScarDekkerWmmaSmem64x64K32Full` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`44.48 KiB` / `45,552 B` com união `u.tr.{a,b}[32][64]` XOR-swizzled `0` SMEM extra + `t_tmp[8]` disjunto, `1×` consumidor `scar_uvv_tile_grad_gemm_kernel`) |
| `ScarDekkerWmmaAcc64x64Full` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (acumuladores persistentes `1x2` `WMMA` `32` regs para motor Full `64x64`, `1×` consumidor `scar_uvv_tile_grad_gemm_kernel`) |
| `scar_dev_dekker_pack_ab64x32_from_reg8` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`1×` consumidor coalescido `scar_uvv_tile_grad_gemm_kernel`; promover no 2º GEMM Full `64x64`) |
| `scar_dev_dekker_wmma_step_64x64_k32_full_presynced` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (passo Full `64x64x32` pré-sincronizado para prefetch `LDG.128` sobreposto, `1×` consumidor `scar_uvv_tile_grad_gemm_kernel`) |
| `scar_dev_dekker_wmma_64x64_full_finalize` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`1×` consumidor `scar_uvv_tile_grad_gemm_kernel`; promover no 2º GEMM Full `64x64`) |
| `scar_dev_mos_eval_chunk_norms_128` | `native/src/cuda/cayley_mos_grouped.cu` | `native/src/cuda/scar_cuda_common.cuh` (normas de bloco de postos `MoS` `<= 32`, `2×` local em `cayley_mos_grouped.cu`) |
| `scar_dev_mos_load_chunk_meta_128` | `native/src/cuda/cayley_mos_grouped.cu` | `native/src/cuda/scar_cuda_common.cuh` (carregador de metadados de 32 tokens `MoS`, `2×` local em `cayley_mos_grouped.cu`) |
| `scar_dev_mos_stage_ub_tile_128` | `native/src/cuda/cayley_mos_grouped.cu` | `native/src/cuda/scar_cuda_common.cuh` (staging 64-col `u_unit`/`b_unit` `MoS`, `3×` local em `cayley_mos_grouped.cu`) |
| `scar_dev_mos_wmma_proj_a_32x32` | `native/src/cuda/cayley_mos_grouped.cu` | `native/src/cuda/scar_cuda_common.cuh` (projeção `WMMA` `X@A_e^T` compartilhada por `MoS` `fwd`/`bwd`, `4×` local em `cayley_mos_grouped.cu`) |
| `scar_dev_prefetch_e8_vernier_raw` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (prefetch não-bloqueante `LDG.32`/`LDG.64` de Vernier 4/8-bit, `8×` local em `e8_substrate.cu`) |
| `scar_dev_hadd_e8_pair_u32` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (`HFMA2` 0.0-ULP exato E8+Vernier em pares FP16, `8×` local em `e8_substrate.cu`) |
| `scar_dev_decode_e8_vernier_cw_h16` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (decodificador 100% 32-bank SMEM `s_e8_h16` + `HFMA2` sem `__constant__`, `2×` local em `e8_substrate.cu`) |
| `scar_dev_load_sanitized_f32` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (load vetorizado templated `<N, CheckBounds, Sanitize>` `float4`/escalar em `e8_substrate.cu`, `6×` local) |
| `scar_dev_store_b64x32_fwd_h16` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (decodificador 1-codeword/thread `STS.128` para `b_hi[64][40]` row-major, `4×` local em `e8_substrate.cu`) |
| `scar_dev_store_b64x32_bwd_h16` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (decodificador 1-codeword/thread transposto `0`-bank-conflict para `b_hi[64][40]`, `4×` local em `e8_substrate.cu`) |
| `scar_dev_scale_reg8_2step` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (reescala pós-prefetch 2-passos `2^E` em 8 registradores, `2×` local em `e8_substrate.cu`) |
| `SCAR_E8_PREPACK_RANGE_MAX` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (teto unificado de faixa dinâmica `2^22 = 4194304.0` para pré-empacotamento `fwd_prep` e `bwd_prep`, `rel_err <= 2^-14 < 1e-4`, `3×` em `e8_substrate.cu`) |
| `scar_e8_any_ext_ptr` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (ponteiro alinhado `uint32_t*` `d_any_ext` dentro de `xa_scratch` quando `N >= 2`, `2×` em `e8_substrate.cu`) |
| `scar_dev_e8_reduce4_max_min_nz` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (redutor escalar Lei-6-puro 4-vias `(max, min_nz, any_nz)`, `2×` em `e8_substrate.cu`) |
| `scar_dev_e8_classify_row_2e_policy` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (classificador único `prepack` vs `ext` + escala `2^E` + `atomicOr(d_any_ext)`, `2×` em `e8_substrate.cu`) |
| `scar_dev_load_prepack_octad_u4` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (load `2× LDG.128` de octade `(hi8, lo8)` em `x_rot_buf`, `3×` em `e8_substrate.cu`) |
| `scar_dev_unpack_prepack_octad_elem_f32` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (unpack escalar de octade `(hi8, lo8)` em `scar_lowrank_proj_fwd_kernel`, `2×` local em `e8_substrate.cu`) |
| `scar_dev_load_xrot_8_f32` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (load transparente `8× f32` ou unpack octad em tiles mistos `e8_fwd_ext`, `2×` local em `e8_substrate.cu`) |
| `scar_dev_e8_fwd_write_epilogue_elem` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (epílogo único low-rank ternário + fast scar + unscale `2^E` de `e8_fwd_prepack` e `e8_fwd_ext`, `2×` em `e8_substrate.cu`) |
| `scar_dev_dekker_pack_a64x32_fast_from_reg8` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (empacotador zero-shuffle `4× F2FP -> 2× STS.128` para `e8_bwd_dxrot_fast`, `2×` local em `e8_substrate.cu`) |
| `scar_dev_ns_tile32_sym_bmat_from_sg` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (espelhamento simétrico `32x32` + `B = b*G + c*G^2` compartilhado por `ns_gram_bmat` e `ns_bmat_from_gram`, `2×` local em `e8_substrate.cu`) |
| `scar_dev_ns_tile32_gram_range` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (acumulador de faixa `K` do Gram `32x32` compartilhado por `ns_gram_bmat` e `ns_gram_part`, `2×` local em `e8_substrate.cu`) |
| `scar_dev_uvv_prepack_stage_k32` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (estágio K=32 swizzled + prefetch sobreposto compartilhado por Pass 1 e Pass 2 de `uvv_prepack_mat_t`, `2×` local em `e8_substrate.cu`) |
| `scar_dev_uvv_prepack_write_elem` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (epílogo único `2^(ea+eb)` de `uvv_tile_grad_prepack` compartilhado entre `sm_70+` e `< sm_70`, `2×` local em `e8_substrate.cu`) |
| `scar_cuda_launch_ns_tile32_steps` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (launcher único `Newton–Schulz` com Split-K automático `n_tiles < 64 && D >= 1024`, `2×` local em `e8_substrate.cu`) |
| `scar_wy_fwd_choose_s_tile_rows` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (seletor adaptativo `s_tile_rows ∈ {64, 32, 16}` para `cuda_wy_fwd_scan`, `1×` local em `scache_uscar_rrr.cu`) |
| `SCAR_WY_FWD_S_TILE_MID` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (tile intermediário `32u` do seletor adaptativo `WY` forward, `1×` local em `scache_uscar_rrr.cu`) |
| `SCAR_WY_FWD_S_TILE_MAX` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (tile amplo `64u` do seletor adaptativo `WY` forward, `2×` local em `scache_uscar_rrr.cu`) |
| `SCAR_WY_FWD_TARGET_CTAS` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (meta `216ULL` CTAs do seletor adaptativo `WY` forward, `2×` local em `scache_uscar_rrr.cu`) |
| `scar_dev_wy_readout_row_warp` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (helper causal readout local de `scache_uscar_rrr.cu`, `1×` local) |
| `scar_dev_wy_gamma_and_deriv_f32` | `native/src/cuda/scache_uscar_rrr.cu` | `native/include/scar_math_2e_core.inc` (derivada `dgam/dbet` local de `scache_uscar_rrr.cu`, `3×` local) |
| `scar_dev_wy_row_chunk_reg64` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (helper register-resident `d_key <= 64` local de `scache_uscar_rrr.cu`, `2×` local) |
| `scar_dev_rrr_qr_deflate_work128` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (helper `.shared`/`.global` estático local de `scache_uscar_rrr.cu`, `2×` local) |
| `scar_dev_biorth_row_exp_2e_warp_f32` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (expoente `2^E` warp-paralelo 32-lanes coalescido compartilhado por `Biorth` e `Online RRR`, `3×` local em `scache_uscar_rrr.cu`) |
| `scar_dev_biorth_factor_gram_2e_block256` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (Gram warp-paralelo + Cholesky `2^E` `256T`, `3×` local em `scache_uscar_rrr.cu`) |
| `scar_dev_biorth_solve_2e_block256` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (TRSM `256T` largura dinâmica `min(256, 1024/m_bkt)` em `8 KiB` SMEM, `3×` local em `scache_uscar_rrr.cu`) |
| `scar_biorth_refresh_duals_2e_block256` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (refresh de polos duais `2^E` `256T`, `4×` local em `scache_uscar_rrr.cu`) |
| `scar_dev_biorth_bwd_bucket_step256` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (helper `<UseSmem>` `256T` warp-paralelo de pullback de bucket biortogonal, `3×` local em `scache_uscar_rrr.cu`) |
| `scar_dev_dekker_pack_16x16_anchored` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (empacotador interno `A[16,16]` com 3 shuffles para `16x64x16` `Dekker-WMMA`, `1×` em `.cuh`) |
| `scar_dev_dekker_pack_64x16_anchored` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (empacotador interno `B[64,16]` com 1 shuffle para `16x64x16` `Dekker-WMMA`, `1×` em `.cuh`) |
| `scar_dev_dekker_wmma_flush_16x64_k16_exact` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (fallback interno `2^E` FP64 por linha em extremos para `16x64x16` `Dekker-WMMA`, `1×` em `.cuh`) |
| `msl_tsallis15_prob_at_generic` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (`1×` em `msl_reflex_score_and_surprise_generic`) |
| `msl_sci2d_quant_eval_cand64` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (`1×` em `msl_sci2d_quantize_blocks_impl`; promover no 2º consumidor MSL) |
| `SCAR_MSL_RUIZ_KEY_EXP_MAX` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (`2047`, `1×` em `scar_metal_sci2d_enc_ruiz_pass2_amax_kernel`) |
| `SCAR_MSL_RUIZ_KEY_MANT_MASK` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (`0x1FFFFFu`, `1×` em `scar_metal_sci2d_enc_ruiz_pass2_finalize_kernel`) |
| `ScarMetalWorkspaceLayout` | `native/src/metal/scar_metal_infer.mm` | `native/src/metal/scar_metal_loader.h` (se `scar_scientific_metal.mm` compartilhar layout de sequência) |
| `scar_metal_compute_ws_layout` | `native/src/metal/scar_metal_infer.mm` | `native/src/metal/scar_metal_loader.h` (se `scar_scientific_metal.mm` compartilhar layout de sequência) |
| `kMetalBusArenaMagic` | `native/src/metal/scar_metal_infer.mm` | `native/src/metal/scar_metal_loader.h` (constante magic `0x534341524D544C31ULL` (`"SCARMTL1"`) da arena `ScarBusStateO1` Metal, `3×` local) |
| `kMetalGemmDirectNMax` | `native/src/metal/scar_metal_infer.mm` | `native/src/metal/scar_metal_loader.h` (limiar `64u` de tokens para despacho direto 2D `(N_max, o_tiles)` Zero-Sync em `scar_metal_infer.mm`, `1×` local) |
| `kMetalGemmMaxTargetTgs` | `native/src/metal/scar_metal_infer.mm` | `native/src/metal/scar_metal_loader.h` (teto-alvo `256u` de threadgroups 2D em `k_e8_fwht64_ternary_gemm`, `1×` local em `scar_metal_infer.mm`) |
| `metal_clamped_tg_256` | `native/src/metal/scar_metal_infer.mm` | `native/src/metal/scar_metal_loader.h` (clamp portátil de `SCAR_GPU_1D_BLOCK_256` ao múltiplo de `threadExecutionWidth <= maxTotalThreadsPerThreadgroup`, `5×` local em `scar_metal_infer.mm`) |
| `scar_cuda_ptr_is_device_or_managed` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`1×` interno em `scar_cuda_ptr_is_device_aligned`; promover para Estado 1 no 2º uso direto) |
| `kSciMetalKernelNames` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (tabela única dos 19 nomes de kernels científicos Metal, local em `scar_scientific_metal.mm`) |
| `kSciMetalKernelCount` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (contagem derivável `sizeof(kSciMetalKernelNames)/sizeof(...)` = `19`, local em `scar_scientific_metal.mm`) |
| `kMetalSciGridStrideCap` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (teto `512u` de threadgroups persistentes grid-stride Metal, local em `scar_scientific_metal.mm`) |
| `metal_sci_grid1d_cap` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (clamp 1D a `kMetalSciGridStrideCap`, `3×` local em `scar_scientific_metal.mm`) |
| `metal_sci_quant_pso` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (seletor `pso_quant_e8`/`pso_quant` por `codec_mode`, `2×` local em `scar_scientific_metal.mm`) |
| `bind_or_copy_blob_view_buf` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (binding Zero-Copy/copy seguro de `ScarBlockViewV6`, `2×` local em `scar_scientific_metal.mm`) |
| `bind_or_stage_mtl_buffer` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (binding unificado RO/RW Zero-Copy/staging seguro em Metal, `20×` local em `scar_scientific_metal.mm`) |
| `encode_metal_sci_stage` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (codificador 1D/2D de estágio de pipeline em `MTLCommandBuffer` compartilhado, `6×` local em `scar_scientific_metal.mm`) |
| `commit_metal_sci_cmd` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (commit/wait/verificação fail-closed único de `MTLCommandBuffer` científico, `4×` local em `scar_scientific_metal.mm`) |
| `dispatch_metal_sci_grid` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (helper single-command-buffer 2D de despacho científico em Metal, `2×` local em `scar_scientific_metal.mm`) |
| `dispatch_metal_sci_1d` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (helper single-command-buffer 1D delegando a `dispatch_metal_sci_grid`, `3×` local em `scar_scientific_metal.mm`) |
| `encode_metal_sci2d_decode_into` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (encadeamento de decode `SC2DSCAR v2` em `MTLCommandBuffer` compartilhado para 2D/3D/SZR6, `3×` local em `scar_scientific_metal.mm`) |
| `encode_metal_nd_decode_into` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (encadeamento de decode 3D `SCARNDv1` em `MTLCommandBuffer` compartilhado para 3D/SZR6, `2×` local em `scar_scientific_metal.mm`) |
| `metal_sci2d_encode_r0_fast` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (hook Metal Zero-Copy 1-command-buffer de encode `SC2DSCAR v2 r=0`, `1×` local em `scar_scientific_metal.mm`) |
| `metal_sci2d_quantize_padded_2d` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (hook Metal de quantização Block-64 `r>0` sobre `scar_sci2d_{pack,unpack}_padded64_*`, `1×` local em `scar_scientific_metal.mm`) |
| `metal_nd_gram_3d_hook` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (hook Metal `MslDdExp` de Gram espectral 3D `SCARNDv1`, `1×` local em `scar_scientific_metal.mm`) |
| `metal_nd_project_3d_hook` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (hook Metal de projeção Tucker 3D `SCARNDv1`, `1×` local em `scar_scientific_metal.mm`) |
| `metal_nd_encode_2d_hook` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (hook Metal de encode 2D de eigenmaps 3D `SCARNDv1`, `1×` local em `scar_scientific_metal.mm`) |
| `metal_nd_decode_2d_hook` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (hook Metal de decode 2D de eigenmaps 3D `SCARNDv1`, `1×` local em `scar_scientific_metal.mm`) |
| `scar_cuda_szr6_store_scalar` | `native/src/cuda/scar_scientific_cuda.cu` | `native/src/cuda/scar_cuda_common.cuh` (gravador escalar unificado por largura `{1,2,4,8}` + `scar_core_maybe_bswap*` em `SZR6 v2` unpack & patch CUDA, `5×` local) |
| `cuda_popcnt_lookup` | `native/src/cuda/scar_scientific_cuda.cu` | `native/src/cuda/scar_cuda_common.cuh` (consulta O(1) de máscara POPCNT 64-bit delegando a `scar_core_popcnt_dir_slot_u64`, `3×` local em `scar_scientific_cuda.cu`) |
| `ScarCudaBlk64Smem` | `native/src/cuda/scar_scientific_cuda.cu` | `native/src/cuda/scar_cuda_common.cuh` (arena SMEM de decodificação de bloco-64 `SC2DSCAR v2`, `3×` local em `scar_scientific_cuda.cu`) |
| `ScarCudaQuant64Smem` | `native/src/cuda/scar_scientific_cuda.cu` | `native/src/cuda/scar_cuda_common.cuh` (arena SMEM de quantização cooperativa 64T `E8`/`D4`, `3×` local em `scar_scientific_cuda.cu`) |
| `scar_cuda_sci2d_decode_one_block64` | `native/src/cuda/scar_scientific_cuda.cu` | `native/src/cuda/scar_cuda_common.cuh` (decodificador único de bloco-64 `SC2DSCAR v2` em `.shared` puro, `2×` local em `scar_scientific_cuda.cu`) |
| `scar_cuda_sci2d_quant_eval_cand64` | `native/src/cuda/scar_scientific_cuda.cu` | `native/src/cuda/scar_cuda_common.cuh` (avaliador cooperativo 64T `E8`/`D4` + FP64 Dual-LS em `.shared` puro, `4×` local em `scar_scientific_cuda.cu`) |
| `scar_cuda_sci2d_quant_write_zero_blk` | `native/src/cuda/scar_scientific_cuda.cu` | `native/src/cuda/scar_cuda_common.cuh` (emissor unificado de bloco-zero / Gate G0 no quantizador CUDA, `3×` local em `scar_scientific_cuda.cu`) |
| `scar_cuda_sci2d_quant_commit_best` | `native/src/cuda/scar_scientific_cuda.cu` | `native/src/cuda/scar_cuda_common.cuh` (commit unificado de melhor candidato `(s_best_u, s_best_c)` em `.shared` puro, `4×` local em `scar_scientific_cuda.cu`) |
| `SCAR_DEKKER_FP16_NORM_MIN_F64` | `native/src/cuda/scar_scientific_cuda.cu` | `native/src/cuda/scar_cuda_common.cuh` (piso normal FP16 `2^-14` de guarda intra-tile no Gram Dekker-WMMA, `2×` local em `scar_scientific_cuda.cu`) |
| `scar_dev_dekker_is_hi_contrast_f32` | `native/src/cuda/scar_scientific_cuda.cu` | `native/src/cuda/scar_cuda_common.cuh` (predicado de contraste `> 2^14` para fallback FP64 em `scar_scientific_cuda.cu`, `1×` interno em `scar_dev_dekker_group_hi_contrast_f32`) |
| `scar_dev_dekker_group_hi_contrast_f32` | `native/src/cuda/scar_scientific_cuda.cu` | `native/src/cuda/scar_cuda_common.cuh` (redutor warp templated `<N, GroupThreads>` de contraste `> 2^14` + norma `L2^2` FP64 em `scar_dev_gram_sym_tile32_k64_range`, `2×` local em `scar_scientific_cuda.cu`) |
| `scar_dev_gram_sym_tile32_k64_range` | `native/src/cuda/scar_scientific_cuda.cu` | `native/src/cuda/scar_cuda_common.cuh` (motor de tile `32x32x64` por faixa `K` compartilhado por Gram single-pass e Split-K, `2×` local em `scar_scientific_cuda.cu`) |
| `scar_dev_gram_sym_certify_and_store` | `native/src/cuda/scar_scientific_cuda.cu` | `native/src/cuda/scar_cuda_common.cuh` (certificador Cauchy–Schwarz `kMinCos=0.20` + contraste FP64 + espelhamento simétrico, `2×` local em `scar_scientific_cuda.cu`) |
| `scar_cuda_atomic_max_pos_f64` | `native/src/cuda/scar_scientific_cuda.cu` | `native/src/cuda/scar_cuda_common.cuh` (`atomicCAS` monotonic FP64 `> 0` para Ruiz Pass-2 Zero-Sync em `scar_scientific_cuda.cu`, `2×` local) |
| `cuda_sci2d_encode_r0_fast_hook` | `native/src/cuda/scar_scientific_cuda.cu` | `native/src/cuda/scar_cuda_common.cuh` (hook CUDA de encode `SC2DSCAR v2 r=0` delegando a `scar_cuda_sci2d_encode_core_async`, `1×` local) |
| `cuda_sci2d_quantize_padded_2d_hook` | `native/src/cuda/scar_scientific_cuda.cu` | `native/src/cuda/scar_cuda_common.cuh` (hook CUDA de quantização Block-64 `r>0` sobre `scar_sci2d_{pack,unpack}_padded64_*`, `1×` local) |
| `cuda_nd_gram_3d_hook` | `native/src/cuda/scar_scientific_cuda.cu` | `native/src/cuda/scar_cuda_common.cuh` (hook CUDA FP64 de Gram espectral 3D `SCARNDv1`, `1×` local) |
| `cuda_nd_project_3d_hook` | `native/src/cuda/scar_scientific_cuda.cu` | `native/src/cuda/scar_cuda_common.cuh` (hook CUDA de projeção Tucker 3D `SCARNDv1`, `1×` local) |
| `cuda_nd_encode_2d_hook` | `native/src/cuda/scar_scientific_cuda.cu` | `native/src/cuda/scar_cuda_common.cuh` (hook CUDA de encode 2D de eigenmaps 3D `SCARNDv1`, `1×` local) |
| `cuda_nd_decode_2d_hook` | `native/src/cuda/scar_scientific_cuda.cu` | `native/src/cuda/scar_cuda_common.cuh` (hook CUDA de decode 2D de eigenmaps 3D `SCARNDv1`, `1×` local) |
| `scar_dev_coop128_reduce_max_f32` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`1×` em `uvv_titan_engine.cu`; promover para Estado 1 no 2º consumidor) |
| `scar_dev_coop128_reduce_max_f64` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`1×` em `uvv_titan_engine.cu`; promover para Estado 1 no 2º consumidor) |
| `scar_dev_coop256_reduce_max_f32` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`1×` em `frontend_f2_scouts.cu`; promover para Estado 1 no 2º consumidor) |
| `scar_dev_coop64_reduce_amax_f64` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (pré-alocado em `.shared` puro para novos kernels 64T) |
| `scar_dev_coop64_reduce_max_f64` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (pré-alocado em `.shared` puro para novos kernels 64T) |
| `scar_dev_coop64_reduce_sum_f32` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (pré-alocado em `.shared` puro para novos kernels 64T) |
| `scar_dev_coop256_reduce_sum_f32` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (pré-alocado em `.shared` puro para novos kernels 256T) |
| `scar_dev_coop256_reduce_max_f64` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (pré-alocado em `.shared` puro para novos kernels 256T) |
| `scar_dev_coop256_reduce_amax_f64` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (pré-alocado em `.shared` puro para novos kernels 256T) |

### Estado 3 — Dívida DRY Aberta
- **0 itens.**

---

## Categoria F — Containers `mmap`, Validadores Lei 1, `.sfield.scar v9`, `.uscar v2`, `.stel`, `.scarshard` & `SZR6`

### Estado 1 — Canônico Compartilhado (Reuso Obrigatório, Zero Bypass)
| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `scar_crc32_compute` | `native/include/scar_containers.h` | C11 / C++20 / CUDA | CRC32 IEEE 802.3 canônico de todos os containers |
| `scar_crc32_shift_zeros` | `native/include/scar_math_2e.h` | C11 / C++20 | Deslocamento $\text{GF}(2)$ de CRC32 sobre zeros à direita |
| `scar_crc32_delta_region` | `native/include/scar_math_2e.h` | C11 / C++20 | Atualização incremental $\text{GF}(2)$ de CRC32 (`< 1 ms` GDPR wipe) |
| `scar_spans64_verify_disjoint` | `native/include/scar_math_2e.h` | C11 / C++20 | Validador global Lei 1 de intervalos disjuntos 64-bit |
| `scar_pack_golden_exec_caps` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Empacotador de capacidades `f2_max_patch_bytes`/`wy_chunk_size` em v9 |
| `scar_unpack_golden_exec_caps` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Desempacotador de capacidades de execução em `GOLDEN_U_LANG` v9 |
| `SCAR_SFIELD_BUS_CAPS_TAG` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Bit 31 `0x80000000u` marcador de capacidades `ring_len`/`biorth_slots` em `HEAD_SCALARS` v9 |
| `scar_pack_sfield_bus_caps` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Empacotador de capacidades `ring_len`/`biorth_slots` em `HEAD_SCALARS` v9 |
| `scar_unpack_sfield_bus_caps` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Desempacotador de capacidades `ring_len`/`biorth_slots` em `HEAD_SCALARS` v9 |
| `scar_sfield_v9_is_primary_e8_lid` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Predicado de camada `E8` primária obrigatória com `rank >= 1` |
| `SCAR_V6_2D_V3_ROW_DEQ_IDX` | `native/include/scar_containers.h` | C11 / C++20 | Índice `0u` de metadado `row_deq` no cabeçalho `.scar v6` 2D v3 |
| `SCAR_V6_2D_V3_GAMMA_OFF_IDX` | `native/include/scar_containers.h` | C11 / C++20 | Índice `1u` de offset `gamma` per-rank no cabeçalho `.scar v6` 2D v3 |
| `SCAR_V6_2D_V3_PADDED_COLS_IDX` | `native/include/scar_containers.h` | C11 / C++20 | Índice `2u` de `padded_cols` no cabeçalho `.scar v6` 2D v3 |
| `SCAR_ND_MAX_DIMS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Posto dimensional máximo `32u` de containers `SCARNDv1` / `SZR6 v2` |
| `SCAR_ND_MAX_D0` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limite espectral `2048u` do eixo `d0` de `SCARNDv1` |
| `SCAR_ND_FLAG_ZERO_FIBER` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Flag `0x01u` de máscara de fibras nulas `SCARNDv1` |
| `SCAR_ND_FLAG_HAS_SPIKES3D` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Flag `0x04u` de spikes 3D bit-exatos `SCARNDv1` |
| `SCAR_ND_FLAG_RAW_BYPASS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Flag `0x08u` de bypass bruto 0-ULP `SCARNDv1` |
| `SCAR_ND_FLAG_KNOWN_MASK` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Máscara `0x0Du` de flags válidas `SCARNDv1` |
| `SCAR_ZARR_DT_BOOL` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Código canônico `0u` de `BOOL` em `SZR6 v2` (`ScarZarrDtype` delega) |
| `SCAR_ZARR_DT_I8` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Código canônico `1u` de `I8` em `SZR6 v2` |
| `SCAR_ZARR_DT_I16` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Código canônico `2u` de `I16` em `SZR6 v2` |
| `SCAR_ZARR_DT_I32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Código canônico `3u` de `I32` em `SZR6 v2` |
| `SCAR_ZARR_DT_I64` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Código canônico `4u` de `I64` em `SZR6 v2` |
| `SCAR_ZARR_DT_U8` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Código canônico `5u` de `U8` em `SZR6 v2` |
| `SCAR_ZARR_DT_U16` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Código canônico `6u` de `U16` em `SZR6 v2` |
| `SCAR_ZARR_DT_U32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Código canônico `7u` de `U32` em `SZR6 v2` |
| `SCAR_ZARR_DT_U64` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Código canônico `8u` de `U64` em `SZR6 v2` |
| `SCAR_ZARR_DT_F16` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Código canônico `9u` de `F16` em `SZR6 v2` |
| `SCAR_ZARR_DT_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Código canônico `10u` de `F32` em `SZR6 v2` |
| `SCAR_ZARR_DT_F64` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Código canônico `11u` de `F64` em `SZR6 v2` |
| `SCAR_ZARR_DT_C64` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Código canônico `12u` de `C64` em `SZR6 v2` |
| `SCAR_ZARR_DT_C128` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Código canônico `13u` de `C128` em `SZR6 v2` |
| `SCAR_ZND_FLAG_RAW_CHUNK` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Flag `0x0001u` de chunk bruto 0-ULP em `SZR6 v2` (`ScarZarr3NdHeaderV2.zflags`) |
| `SCAR_ZND_FLAG_AUTH_V64` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Flag `0x0002u` de autenticação 64-bit em `SZR6 v2` (`ScarZarr3NdHeaderV2.zflags`) |
| `SCAR_ZND_FLAG_BIG_ENDIAN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Flag `0x0004u` de ordenação big-endian em `SZR6 v2` (`ScarZarr3NdHeaderV2.zflags`) |
| `SCAR_ZND_FLAG_ND_TUCKER` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Flag `0x0008u` de decomposição Tucker N-D em `SZR6 v2` (`ScarZarr3NdHeaderV2.zflags`) |
| `SCAR_ZND_FLAG_F64_EXP2E` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Flag `0x0010u` de expoente FP64 `2^E` em `SZR6 v2` (`ScarZarr3NdHeaderV2.zflags`) |
| `SCAR_ZND_FLAG_F64_PATCH` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Flag `0x0020u` de patches FP64 exatos em `SZR6 v2` (`ScarZarr3NdHeaderV2.zflags`) |
| `SCAR_ZND_FLAG_EXACT_ELEM_U64` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Flag `0x0040u` de transporte lossless `uint64_t` bit-exato em `SZR6 v2` (`ScarZarr3NdHeaderV2.zflags`) |
| `scar_mmap_open` | `native/include/scar_containers.h` | C11 / C++20 / CUDA | Abertura `mmap` segura (regular file only, sem symlink-race) |
| `scar_mmap_close` | `native/include/scar_containers.h` | C11 / C++20 / CUDA | Fechamento seguro `munmap` + `close` de `ScarMmapView` |
| `scar_v6_max_encoded_bytes` | `native/include/scar_codec_internal.h` | C11 / C++20 | Capacidade máxima determinística de container `.scar v6` 1D |
| `scar_v6_encode_f32_to_buf` | `native/include/scar_codec_internal.h` | C11 / C++20 | Codificador canônico `.scar v6` 1D em buffer |
| `scar_v6_max_encoded_2d_bytes` | `native/include/scar_api.h` | C11 / C++20 | Capacidade máxima determinística de container `.scar v6` 2D (`SC2DSCAR v1/v3`) |
| `scar_v6_encode_2d_f32_to_buf` | `native/include/scar_api.h` | C11 / C++20 | Codificador canônico `.scar v6` 2D em buffer |
| `scar_v6_decode_f32_from_buf` | `native/include/scar_codec_internal.h` | C11 / C++20 | Decodificador canônico `.scar v6` 1D/2D com verificação Lei 1 |
| `scar_sfield_v9_max_descriptors` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Limite superior `40u + 26u * num_cycles` de descritores v9 |
| `scar_sfield_v9_find_desc` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Busca de descritor `const` por `layer_id` em `.sfield.scar v9` |
| `scar_sfield_v9_find_mut_desc` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Busca de descritor mutável por `layer_id` em `.sfield.scar v9` |
| `scar_sfield_v9_parse_mos_top_k` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Parser seguro de `mos_top_k` imune a `+Inf`/`NaN` UB |
| `scar_sfield_v9_extract_config_and_core_f32` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Extrator + validador único de config e 11 tensores F32 v9 |
| `scar_sfield_v9_validate_f32_desc` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Validador fail-closed de descritor F32 v9 (bounds + alinhamento + finitude) |
| `scar_sfield_v9_validate_e8_scar_op` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Validador fail-closed de operador `E8 + TA/TB 2-bit` v9 |
| `scar_sfield_v9_has_any_mos_desc` | `native/include/scar_operator_core.h` | C11 / C++20 | Varredura $\mathcal{O}(N_{\text{desc}})$ única de presença dos 10 descritores `MoS` em ciclos `0..M-1` |
| `scar_sfield_v9_reconcile_mos_presence` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Reconciliador fail-closed único de flag `SCAR_SFIELD_FLAG_HAS_MOS` vs descritores `MoS` (CPU/Metal/CUDA) |
| `scar_sfield_v9_validate_mos_bank` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Validador fail-closed de banco `MoS` (5 descritores) v9 |
| `scar_sfield_v9_verify_layout_bytes` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Verificador canônico Lei 1 de `.sfield.scar v9` (wrapper de `_ex`) |
| `scar_sfield_v9_verify_layout_bytes_ex` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Verificador granular Lei 1 (magic/CRC/disjunção/unicidade `layer_id`) |
| `scar_cpu_engine_get_config` | `native/include/scar_api.h` | C11 / C++20 | Acessor TOCTOU-free da configuração carregada em `ScarCpuEngine` |
| `scar_metal_engine_get_config` | `native/include/scar_api.h` | C11 / ObjC++ | Acessor TOCTOU-free da configuração carregada em `ScarMetalEngine` |
| `scar_titan_cuda_engine_get_config` | `native/include/scar_api.h` | C11 / C++20 / CUDA | Acessor TOCTOU-free da configuração carregada em `ScarTitanCudaEngine` |
| `scar_titan_cuda_set_exec_thresholds` | `native/include/scar_api.h` | C11 / C++20 / CUDA | Configurador fail-closed Zero-Sync de limiares `F2`/`Gate G0/S1/S2` em `ScarTitanCudaEngine` |
| `scar_sci2d_config_validate_tolerances` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Validador fail-closed de `max_rel_err` e `abs_tolerance` |
| `scar_szr6_inspect_version` | `native/include/scar_codec_internal.h` | C11 / C++20 | Discriminador único `SZR6 v1` (`<f4`) vs `SZR6 v2` (`N-D`) |
| `scar_zarr3_nd_verify_v2_bytes` | `native/include/scar_scientific_codec.h` | C11 / C++20 | Verificador fail-closed Lei 1 de container `SZR6 v2` |
| `scar_shard_verify_mmap` | `native/include/scar_api.h` | C11 / C++20 / CUDA | Verificador fail-closed Lei 1 de `.scarshard` `mmap` |
| `scar_stel_pack_train_scalars16` | `native/include/scar_containers.h` | C11 / C++20 / CUDA | Empacotador único do schema de 16 escalares `.stel` (`SCARTEL1`) |
| `scar_stel_create_file` | `native/include/scar_containers.h` | C11 / C++20 / CUDA | Criador atômico de anel de telemetria `.stel` (`SCARTEL1`) |
| `scar_stel_append_frame` | `native/include/scar_containers.h` | C11 / C++20 / CUDA | Append lock-free de frame em anel `.stel` (`CRC32` incremental) |
| `scar_stel_read_latest` | `native/include/scar_containers.h` | C11 / C++20 / CUDA | Leitor fail-closed do frame mais recente de `.stel` |
| `scar_stel_verify_bytes` | `native/include/scar_codec_internal.h` | C11 / C++20 | Verificador fail-closed Lei 1 de cabeçalho e payload `.stel` (`scar_cli.c` + `scar_physics_bench.c`) |
| `uscar_v2_verify_full_bytes` | `native/include/scar_api.h` | C11 / C++20 / CUDA | Verificador completo Lei 1 de cartuchos `.uscar v2` |
| `uscar_v2_refresh_bucket_duals` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Atualização de polos duais `2^E` por bucket em `.uscar v2` |
| `uscar_v2_build_bucket_centroids_e8` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Construtor de centroides `Gosset E8` dos buckets `.uscar v2` |
| `uscar_v2_compute_slot_crc` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Computador único de `slot_crc32` (`pole` + `A` + `B`) em `.uscar v2` |
| `uscar_v2_validate_cartridge_slot` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Validador Lei 1 de slot/CRC32 de cartucho `.uscar v2` |
| `uscar_v2_verify_or_create_for_dim` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Verificador/criador fail-closed de dimensão e permissão RW `.uscar v2` |

### Estado 2 — Uso Único (`<= 1` uso direto ou `1` TU local, Alvo de Promoção Definido)
| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `scar_v6_emit_raw_bypass_common` | `native/src/c99/scar_container.c` | `native/include/scar_codec_internal.h` (se `scar_scientific_2d.c` passar a emitir bypass `.scar v6` v3) |
| `scar_v6_blk_geom` | `native/src/c99/scar_container.c` | `native/include/scar_codec_internal.h` (geometria de bloco-64 `.scar v6` 2D, `2×` local em `scar_container.c`) |
| `scar_v6_eval_scar_blk64` | `native/src/c99/scar_container.c` | `native/include/scar_codec_internal.h` (avaliador de bloco-64 ternário `.scar v6` 2D v1/v3, `2×` local em `scar_container.c`) |
| `scar_v6_compact_spikes_inplace` | `native/src/c99/scar_container.c` | `native/include/scar_codec_internal.h` (compactação in-place de spikes `.scar v6` 1D/2D v3, `2×` local em `scar_container.c`) |
| `scar_v9_reserve_model_descriptors` | `native/src/c99/scar_container.c` | `native/include/scar_codec_internal.h` (se outro construtor de `.sfield.scar v9` surgir) |
| `scar_sci2d_reserve_popcnt_section` | `native/src/c99/scar_scientific_2d.c` | `native/include/scar_codec_internal.h` (se outro container científico usar seções POPCNT) |
| `scar_sci2d_validate_popcnt_section` | `native/src/c99/scar_scientific_2d.c` | `native/include/scar_codec_internal.h` (se outro validador científico verificar seções POPCNT) |
| `scar_sci2d_ruiz_equilibrate_axis_f64` | `native/src/c99/scar_scientific_2d.c` | `native/include/scar_codec_internal.h` (loop local 1-eixo delegando a `scar_sci2d_ruiz_equilibrate_elem_f64`, `4×` local em `scar_scientific_2d.c`) |
| `scar_sci2d_run_quantize_pass` | `native/src/c99/scar_scientific_2d.c` | `native/include/scar_codec_internal.h` (despacho local unificado GPU/CPU de quantização Pass 1 & Pass 2, `2×` local em `scar_scientific_2d.c`) |
| `scar_sci2d_eval_scar_mat_worker` | `native/src/c99/scar_scientific_2d.c` | `native/include/scar_codec_internal.h` (worker paralelo `O(eff_rank * numel)` de avaliação `s_cur` no refit `gamma_ranks`, `1×` local em `scar_scientific_2d.c`) |
| `scar_sci2d_gamma_refit_row_worker` | `native/src/c99/scar_scientific_2d.c` | `native/include/scar_codec_internal.h` (worker paralelo de soma de linha do refit `gamma_ranks` `1T == MT` bit-exato, `1×` local em `scar_scientific_2d.c`) |
| `scar_sci2d_gamma_update_scur_worker` | `native/src/c99/scar_scientific_2d.c` | `native/include/scar_codec_internal.h` (worker paralelo de atualização incremental `s_cur += delta_g * b * a`, `1×` local em `scar_scientific_2d.c`) |
| `scar_nd_synth_slice_worker` | `native/src/c99/scar_scientific_nd_zarr.c` | `native/include/scar_codec_internal.h` (worker paralelo de síntese espectral 3D `SCARNDv1`, `2×` local em encode/decode) |
| `SCAR_ZND_FLAG_KNOWN_MASK` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (máscara `0x007Fu` de validação `SZR6 v2`; `1×` em `scar_scientific_nd_zarr.c`) |
| `scar_core_zarr_dtype_elem_bytes` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (largura `{1,2,4,8,16}` dos 14 dtypes `SZR6 v2`; `1×` produção via `scar_zarr_dtype_elem_bytes`) |
| `scar_bv6_u8_offset_or` | `native/include/scar_scientific_codec.h` | Já em `scar_scientific_codec.h` (helper interno de offset `uint8_t` bounds-checked de `ScarBlockViewV6`, `7×` interno em `scar_scientific_codec.h`) |
| `scar_bv6_block_scale` | `native/include/scar_scientific_codec.h` | Já em `scar_scientific_codec.h` (oráculo exclusivo de teste em `test_scar_scientific_adversarial.c`/`test_titan_cuda.cu`, `0` chamadores de produção) |
| `scar_bv6_row_exp2` | `native/include/scar_scientific_codec.h` | Já em `scar_scientific_codec.h` (oráculo exclusivo de teste em `test_scar_scientific_adversarial.c`/`test_titan_cuda.cu`, `0` chamadores de produção) |

### Estado 3 — Dívida DRY Aberta
- **0 itens.**

---

## Categoria G — I/O Atômico (`O_EXCL`), Alinhamento, Overflow-Safe, CLI, `Auto-Grow` & Testes

### Estado 1 — Canônico Compartilhado (Reuso Obrigatório, Zero Bypass)
| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `SCAR_ALIGN32` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Macro portátil de alinhamento 32B (`_Alignas(32)`/`alignas(32)`) para buffers SIMD `D4 VQ4` |
| `SCAR_ALIGN64` | `native/include/scar_containers.h` | C11 / C++20 / CUDA | Alinhamento `size_t` a 64 bytes |
| `SCAR_ALIGN64_U64` | `native/include/scar_containers.h` | C11 / C++20 / CUDA | Alinhamento `uint64_t` a 64 bytes |
| `scar_align64_uptr` | `native/include/scar_containers.h` | C11 / C++20 / CUDA | Alinhamento `uintptr_t` a 64 bytes (arenas host/GPU) |
| `scar_make_tmp_path` | `native/include/scar_containers.h` | C11 / C++20 / CUDA | Composição segura de caminho temporário com checagem de truncamento |
| `scar_fmt_tmp_path` | `native/include/scar_containers.h` | C11 / C++20 / CUDA | Formatação `printf`-checked de caminho temporário seguro |
| `scar_checked_mul_sz` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Multiplicação `size_t` *overflow-safe* |
| `scar_checked_mul3_sz` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Multiplicação tripla `a * b * c` em `size_t` *overflow-safe* |
| `scar_checked_add_sz` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Adição `size_t` *overflow-safe* |
| `scar_checked_add_u64` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Adição `uint64_t` *overflow-safe* |
| `scar_range_in_bounds_u64` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Verificação *overflow-safe* `[off, off + len) <= total` em `uint64_t` |
| `scar_checked_add_align64` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Acumulação 64B-alinhada *overflow-safe* |
| `scar_checked_align_pow2_sz` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Alinhamento `size_t` para potência de 2 *overflow-safe* (`4B`, `64B`, etc.) |
| `scar_scratch_arena_init` | `native/include/scar_api.h` | C11 / C++20 | Inicializador 64B-alinhado de `ScarScratchArena` (0-malloc steady-state) |
| `scar_scratch_arena_alloc64` | `native/include/scar_api.h` | C11 / C++20 | Alocador bump 64B-alinhado em `ScarScratchArena` |
| `scar_scratch_arena_free` | `native/include/scar_api.h` | C11 / C++20 | Liberação segura de `ScarScratchArena` |
| `scar_arena_init_heap` | `native/include/scar_scientific_codec.h` | C11 / C++20 | Wrapper público científico de inicialização heap de `ScarScratchArena` |
| `scar_arena_destroy` | `native/include/scar_scientific_codec.h` | C11 / C++20 | Wrapper público científico de liberação de `ScarScratchArena` |
| `scar_arena_alloc64` | `native/include/scar_scientific_codec.h` | C11 / C++20 | Wrapper público científico de alocação bump 64B em `ScarScratchArena` |
| `scar_arena_mark` | `native/include/scar_scientific_codec.h` | C11 / C++20 | Checkpoint de topo de `ScarScratchArena` (escopos aninhados 0-malloc) |
| `scar_arena_reset` | `native/include/scar_scientific_codec.h` | C11 / C++20 | Restauração de topo de `ScarScratchArena` para marca anterior |
| `scar_arena_has_room` | `native/include/scar_codec_internal.h` | C11 / C++20 | Verificação *overflow-safe* de folga em `ScarScratchArena` |
| `scar_aligned_alloc64` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Alocação heap 64B-alinhada única (`posix_memalign` centralizado) |
| `scar_aligned_alloc_page` | `native/include/scar_codec_internal.h` | C11 / C++20 | Alocação heap alinhada a página OS (`sysconf(_SC_PAGESIZE)`, fallback `4096B`; `Zero-Copy` Apple Metal / POSIX) |
| `scar_cmp_f64_asc` | `native/include/scar_codec_internal.h` | C11 / C++20 | Comparador `qsort` ascendente `double` (imune a subtração overflow) |
| `scar_ld_u16` | `native/include/scar_codec_internal.h` | C11 / C++20 | Leitura alinhamento-segura `uint16_t` via `memcpy` (Lei 8) |
| `scar_ld_i16` | `native/include/scar_codec_internal.h` | C11 / C++20 | Leitura alinhamento-segura `int16_t` via `memcpy` (Lei 8) |
| `scar_ld_u32` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Leitura alinhamento-segura `uint32_t` via `memcpy` (Lei 8) |
| `scar_ld_u64` | `native/include/scar_codec_internal.h` | C11 / C++20 | Leitura alinhamento-segura `uint64_t` via `memcpy` (Lei 8) |
| `scar_ld_f32` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Leitura alinhamento-segura `float` via `memcpy` (Lei 8) |
| `scar_st_u16` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Escrita alinhamento-segura `uint16_t` via `memcpy` (Lei 8) |
| `scar_st_u32` | `native/include/scar_codec_internal.h` | C11 / C++20 | Escrita alinhamento-segura `uint32_t` via `memcpy` (Lei 8) |
| `scar_st_u64` | `native/include/scar_codec_internal.h` | C11 / C++20 | Escrita alinhamento-segura `uint64_t` via `memcpy` (Lei 8) |
| `scar_st_f32` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Escrita alinhamento-segura `float` via `memcpy` (Lei 8) |
| `scar_ld_be16` | `native/include/scar_codec_internal.h` | C11 / C++20 | Leitura big-endian `uint16_t` (FITS/NetCDF/Zarr) |
| `scar_ld_be32` | `native/include/scar_codec_internal.h` | C11 / C++20 | Leitura big-endian `uint32_t` |
| `scar_ld_be64` | `native/include/scar_codec_internal.h` | C11 / C++20 | Leitura big-endian `uint64_t` |
| `scar_ld_le16` | `native/include/scar_codec_internal.h` | C11 / C++20 | Leitura explicitamente little-endian `uint16_t` (GZIP/ZIP/WFDB/Zarr) |
| `scar_ld_le_i16` | `native/include/scar_codec_internal.h` | C11 / C++20 | Leitura explicitamente little-endian `int16_t` (EDF/Zarr) |
| `scar_ld_le32` | `native/include/scar_codec_internal.h` | C11 / C++20 | Leitura explicitamente little-endian `uint32_t` (GZIP/ZIP/Zarr) |
| `scar_byte_ranges_overlap` | `native/include/scar_containers.h` | C11 / C++20 / CUDA | Verificador *overflow-safe* de sobreposição de faixas de memória para guardas de aliasing |
| `scar_write_all_fd` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Escrita completa `EINTR`-safe sobre descritor POSIX |
| `scar_open_regular_fd` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Abertura segura de arquivo regular (`S_ISREG` + rejeição de FIFO/dir) |
| `scar_fopen_regular_ro` | `native/include/scar_codec_internal.h` | C11 / C++20 | Abertura segura `FILE*` somente-leitura (`S_ISREG` + rejeição de FIFO/dir) |
| `scar_paths_may_alias` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Anti-aliasing POSIX 128-saltos + `lstat` fail-closed |
| `scar_open_unique_tmp_fd` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Abertura exclusiva `O_CREAT \| O_EXCL` (zero `O_TRUNC`) |
| `scar_write_buffer_atomic` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Escrita atômica `O_EXCL + fsync + rename` de buffer |
| `scar_copy_file_atomic` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Cópia atômica `O_EXCL + fsync + rename` (snapshot `.best.uscar`) |
| `scar_atomic_file_open` | `native/include/scar_codec_internal.h` | C11 / C++20 | Stream `FILE*` atômico (`O_EXCL`, zero write-`fopen`) |
| `scar_atomic_file_commit` | `native/include/scar_codec_internal.h` | C11 / C++20 | Commit `fflush + fsync + fclose + rename` com rollback automático |
| `scar_atomic_file_abort` | `native/include/scar_codec_internal.h` | C11 / C++20 | Rollback `fclose + unlink` de `ScarAtomicFile` |
| `scar_monotonic_seconds` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Relógio monotônico único (`CLOCK_MONOTONIC`, segundos) |
| `scar_monotonic_ms` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Relógio monotônico único (milissegundos) |
| `scar_grow_trigger_str` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Rótulo curto/detalhado de `SCAR_GROW_TRIGGER_*` |
| `scar_cli_check_path_aliasing` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Matriz fail-closed de anti-aliasing outputs × inputs em CLIs |
| `scar_canonical_eval_run_backend` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Executor unificado de avaliação canônica `L_FY` + `SCache` $\mathcal{O}(1)$ (`AGENTS.md §4.3`) |
| `scar_cli_parse_f32_nonneg` | `native/include/scar_cli_args.h` | C11 / C++20 / CUDA | Parser fail-closed de `float >= 0` (rejeita `NaN`/`Inf`/`0x`/`-0.0`) |
| `scar_cli_parse_f32_bounded` | `native/include/scar_cli_args.h` | C11 / C++20 / CUDA | Parser fail-closed de `float` em `[min_v, max_v]` (inclusive `min_v < 0`) |
| `scar_cli_parse_u32_bounded` | `native/include/scar_cli_args.h` | C11 / C++20 / CUDA | Parser fail-closed de `uint32_t` em `[min_v, max_v]` |
| `scar_cli_parse_u64_bounded` | `native/include/scar_cli_args.h` | C11 / C++20 / CUDA | Parser fail-closed de `uint64_t` em `[min_v, max_v]` |
| `scar_cli_parse_i32_bounded` | `native/include/scar_cli_args.h` | C11 / C++20 / CUDA | Parser fail-closed de `int` em `[min_v, max_v]` |
| `scar_cli_parse_u32_mult64` | `native/include/scar_cli_args.h` | C11 / C++20 / CUDA | Parser fail-closed de múltiplo exato de 64 em `[64, 65472]` |
| `scar_cli_is_help_arg` | `native/include/scar_cli_args.h` | C11 / C++20 / CUDA | Predicado único de flag `--help` / `-h` em loop de opções (nunca sequestra valores literais) |
| `scar_cli_is_flag_or_help_arg` | `native/include/scar_cli_args.h` | C11 / C++20 / CUDA | Predicado de rejeição de flags (`-h`/`--help`/`--*`) e strings vazias em caminhos/posicionais |
| `scar_cli_parse_path_arg` | `native/include/scar_cli_args.h` | C11 / C++20 / CUDA | Parser Lei 10 de argumento de caminho de arquivo (impede sequestro de flags como filename) |
| `scar_cli_cosine_lr_scale` | `native/include/scar_cli_args.h` | C11 / C++20 / CUDA | Resfriamento cosseno determinístico (Zero-Gaussiana) |
| `scar_cli_warmup_cosine_lr_scale` | `native/include/scar_cli_args.h` | C11 / C++20 / CUDA | Warmup linear determinístico + resfriamento cosseno (Zero-Gaussiana, `scar_train` + `scar_lean`) |
| `scar_cli_default_ckpt_every` | `native/include/scar_cli_args.h` | C11 / C++20 / CUDA | Wrapper CLI sobre `scar_default_ckpt_every` (`>= 10` passos) |
| `scar_cli_should_update_best_cap` | `native/include/scar_cli_args.h` | C11 / C++20 / CUDA | Predicado único de atualização do par `.best` (`loss_tsallis_cap >= 0`) |
| `scar_cli_derive_best_sfield_path` | `native/include/scar_cli_args.h` | C11 / C++20 / CUDA | Derivação `<stem>.sfield.scar -> <stem>.best.sfield.scar` |
| `scar_cli_derive_best_uscar_path` | `native/include/scar_cli_args.h` | C11 / C++20 / CUDA | Derivação `<stem>.uscar -> <stem>.best.uscar` |
| `scar_cosine_similarity_f32_f64` | `native/include/scar_cli_args.h` | C11 / C++20 / CUDA | Cosseno FP64 fail-closed (`NaN`/`Inf` -> `0.0`, subnormal-safe `1e-300`) |
| `scar_auto_grow_resolve_plan` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Planejador único `Lean -> Titan` (7 eixos, CPU/CUDA) |
| `scar_auto_grow_tracker_update` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Rastreador único EMA de gatilhos `VORONOI_STALL` / `CAP_PLATEAU` |
| `SCAR_PARALLEL_MAX_WORKERS` | `native/include/scar_operator_core.h` | C11 / C++20 | Teto canônico `16u` de workers do despachante multi-core `scar_parallel_chunks_run` |
| `ScarParallelChunkFn` | `native/include/scar_operator_core.h` | C11 / C++20 | Callback de trabalho por chunk do despachante multi-core soberano |
| `scar_parallel_chunks_run` | `native/include/scar_operator_core.h` | C11 / C++20 | Despachante multi-core reentrante (`Apple GCD` / `POSIX pthreads`, `SCAR_NUM_THREADS`, `0` malloc) |
| `scar_parallel_set_max_threads` | `native/include/scar_operator_core.h` | C11 / C++20 | Controle atômico programático de limite de threads (`1..16`, `0 = auto/env`) |
| `scar_parallel_get_max_threads` | `native/include/scar_operator_core.h` | C11 / C++20 | Leitor atômico de concorrência efetiva (override -> `SCAR_NUM_THREADS` -> CPUs online) |
| `SCAR_TEST_CHECK_TRUE` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Macro padrão fail-closed de asserção em suítes nativas |
| `scar_test_now_ms` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Wrapper monotônico em ms para testes |
| `scar_test_wall_sec` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Wrapper monotônico em segundos para testes |
| `scar_test_cos_f32` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Cosseno FP32 delegando a `scar_cosine_similarity_f32_f64` |
| `scar_test_v9_has_lid` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Predicado de presença de `layer_id` delegando a `scar_sfield_v9_find_desc` |
| `scar_test_reseal_v9_hdr_payload_only` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Resselo de `payload_crc32` + `hdr_crc32` em `.sfield.scar v9` (preserva `tensor_crc32`) |
| `scar_test_reseal_v9_crcs` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Resselo bounds-checked + alignment-safe de CRCs `.sfield.scar v9` |
| `scar_test_reseal_v6_crcs` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Resselo único de `payload_crc32` + `hdr_crc32` em `.scar v6` |
| `scar_test_reseal_uscar_v2_crcs` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Resselo único de `payload_crc32` + `hdr_crc32` em `.uscar v2` |
| `scar_test_all_finite_f32` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Verificação de finitude de array `float32` em testes |
| `scar_test_cos_strict_f64` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Cosseno estrito de paridade (rejeita `NaN`/`Inf` com `-1.0`) |
| `scar_test_check_2bit_ternary` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Wrapper de teste sobre `scar_ternary_matrix_validate_2bit` |
| `scar_test_fill_m56_decode_matrix` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Gerador determinístico de matriz `SC2DSCAR v2` para testes `M5.6` (`T18` + `Gate 11.8`) |
| `scar_test_fill_m56_quant_blocks16` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Gerador determinístico de 16 blocos-64 (extremos IEEE-754) para `M5.6` (`T18` + `Gate 11.8`) |
| `scar_test_build_m56_oblique_basis` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Construtor determinístico da base oblíqua `U_J`/`U_tilde_J` para `M5.6` (`T18` + `Gate 11.8`) |
| `scar_test_fill_m56_oblique_frames` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Gerador determinístico de quadros `in_d_by_t` para `M5.6` (`T18` + `Gate 11.8`) |
| `scar_test_fill_p4_nd_cube_and_spikes` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Gerador determinístico de volume 3D `SCARNDv1` + 4 spikes adversariais (`T19` + `Gate 11.12`) |
| `scar_test_fill_p4_szr6_dtype_buf` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Gerador determinístico dos 14 dtypes LE/BE `SZR6 v2` com extremos IEEE-754/inteiros (`T19` + `Gate 11.12`) |
| `scar_test_fill_p5_sci2d_adversarial_field` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Gerador determinístico adversarial `SC2DSCAR v2` P5 (18-décadas `1e-12/1e+6`, `G0`, `-0.0f`, `sNaN`, `±Inf`, subnormal; `T20` + `Gate 11.13`) |
| `scar_test_fill_p5_compressible_lossless_field` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Gerador determinístico compressível `RAW_BYPASS == 0` 0-ULP (Exploit A single-rounding + Exploit B `2^-17/FLT_MAX` subnormal `bscale`; `T20` + `Gate 11.13`) |
| `scar_test_fill_p5_subnormal_3d_cube` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Gerador determinístico 3D all-subnormal `1e-42f` anti-FTZ Gram (`T20` + `Gate 11.13`) |

### Estado 2 — Uso Único (`<= 1` uso direto ou `1` TU local, Alvo de Promoção Definido)
| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `scar_resolve_tmpdir` | `native/include/scar_containers.h` | Já em `scar_containers.h` (`1×` em `scar_container.c`; promover para Estado 1 no 2º chamador) |
| `scar_arena_init_ext` | `native/include/scar_scientific_codec.h` | Já em `scar_scientific_codec.h` (API pública de arena sobre buffer externo 64B via `scar_align64_uptr`) |
| `parse_trimmed_f64_str` | `native/src/physics/scar_physics_io.c` | `native/include/scar_cli_args.h` (parser `strtod` com trim local em `scar_physics_io.c`, `2×` local) |
| `parse_trimmed_i64_str` | `native/src/physics/scar_physics_io.c` | `native/include/scar_cli_args.h` (parser `strtoll` com trim local em `scar_physics_io.c`, `2×` local) |
| `scar_canonical_eval_print_summary` | `native/include/scar_codec_internal.h` | Já em `scar_codec_internal.h` (`1×` em `scar_train_main.cu`; promover para Estado 1 no 2º chamador) |
| `scar_cli_parse_f64_nonneg` | `native/include/scar_cli_args.h` | Já em `scar_cli_args.h` (`1×` em `scar_cli.c`; promover para Estado 1 no 2º chamador) |
| `SCAR_BENCH_MAX_ELEMS` | `native/tools/scar_physics_bench.c` | `native/include/scar_cli_args.h` (teto `67108864u` de elementos em `codec-bench`/`gather-bench`, `2×` local em `scar_physics_bench.c`) |
| `bench_ligo_detector` | `native/tools/scar_physics_bench.c` | `native/include/scar_physics_lab.h` (se surgir 2ª ferramenta de benchmark físico) |
| `bench_rfi_core` | `native/tools/scar_physics_bench.c` | `native/include/scar_physics_lab.h` (se surgir 2ª ferramenta de benchmark físico) |
| `parse_nd_shape` | `native/src/cli/scar_cli.c` | `native/include/scar_cli_args.h` (se outro CLI aceitar `--nd D0,D1,D2,...`) |
| `lean_run_autoregressive_infer` | `native/src/cli/scar_lean_main.c` | `native/include/scar_cli_args.h` (se outro CLI executar inferência autorregressiva multi-backend) |
| `run_val_shard_eval` | `native/src/cuda/scar_train_main.cu` | `native/src/cuda/scar_cuda_common.cuh` (se outro binário CUDA rodar avaliação held-out `--val-shard`) |

### Estado 3 — Dívida DRY Aberta
- **0 itens.**
