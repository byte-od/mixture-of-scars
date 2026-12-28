# Catálogo DRY — Core CUDA — `scar_cuda_common.cuh` (IEEE-754 `2^E`, `E8`, `FWHT-64`, `Dekker-WMMA`, `MGS2`, `UVV`, `Cayley`, `MoS`)

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `CORE7`** · **`86` Estado 1 + `122` Estado 2 = `208` símbolos (`0` Estado 3)**

### Estado 1 — Canônico Compartilhado (`>= 2` usos ativos)

| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `scar_dev_unit_proj_grad_f32` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Pullback tangente unitário `((g - dot_gu * u) * inv_n)` FP64->FP32 |
| `scar_dev_mat8_dot128_f64` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Produto interno cooperativo 128T de 8 linhas em `.shared` puro (`2` barreiras vs `16`; `Behrens–Scharf` fwd + `GoldenSlice` fwd/bwd, `4×` em `.cuh`/`.cu`) |
| `scar_dev_mat8_sub_elem_f64` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Subtração elemento-a-elemento de projeção rank-8 `base - sum_k coeff8[k] * mat8[k, d]` |
| `SCAR_VORONOI_DELTA_4BIT` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Passo diádico `0.125f` (`2^-3`, `< 0.15625f` zero ping-pong em `E8-MultiShell`) de Vernier 4-bit `UVV` |
| `SCAR_DEKKER_FP16_INV_SCALE` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Fator inverso `1/2048` (`2^-11`) do split 2-slice `Dekker-WMMA` FP16 |
| `ScarStreamingE8Accum` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Acumulador de tiles streaming `E8` + `ATLS` (`< 4.5 MiB`) |
| `ScarCudaUscarMirror` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Espelho VRAM Zero-Sync de cartuchos `.uscar v2` (`RRR`) |
| `scar_dev_uvv_joint_e8_ms_vernier4_min_mse_impl` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Decomposição algébrica separável exata $\mathcal{O}(32)$ `<Real>` sobre todas as `961` candidatas `E8-MultiShell + Vernier-4` (`FP32` + `FP64`) |
| `scar_dev_warp32_fwht64_norm_f32` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | `FWHT-64` ortogonal FP32 em registradores warp-32 (0 SMEM, 0 `.local`, Lei 6 pura) |
| `scar_dev_warp32_fwht64_norm_f64` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | `FWHT-64` ortogonal FP64 em registradores warp-32 (0 SMEM, 0 `.local`, Lei 6 pura) |
| `scar_dev_warp32_fwht64_signed_prescaled_f32` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | `FWHT-64` assinado pré-escalado warp-32 em registradores (`.uscar v2` `scar_qw4_cuda.cu`) |
| `scar_dev_sanitize` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Sanitização FP32 device (`NaN -> 0.0f`, `±Inf -> ±FLT_MAX`) |
| `scar_dev_clamp_finite` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Clamp finito `[lo, hi]` em device (fail-closed em `NaN`) |
| `scar_dev_clamp_f64_to_f32` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Clamp FP64 -> FP32 finito `[-FLT_MAX, +FLT_MAX]` em device |
| `scar_warp_reduce_sum_f64` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Redução warp-level soma FP64 via `__shfl_xor_sync` |
| `scar_warp_reduce_max_f64` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Redução warp-level máximo `fmax` FP64 (`NaN`-seguro) via `__shfl_xor_sync` |
| `scar_dev_fwht64_2stage_smem` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Transformada `FWHT-64` 2-estágios sobre buffer `smem64[64]` fornecido pelo chamador |
| `scar_dev_coop128_reduce_sum_f64` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Redução cooperativa 128T soma FP64 em `.shared` puro (`0` `sd_red*`) |
| `scar_dev_coop128_reduce_amax_f64` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Redução cooperativa 128T `\|max\|` FP64 em `.shared` puro |
| `scar_dev_coop64_reduce_sum_f64` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Redução cooperativa 64T soma FP64 em `.shared` puro |
| `scar_dev_coop64_reduce_amax_f32` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Redução cooperativa 64T `\|max\|` FP32 em `.shared` puro |
| `scar_dev_coop256_reduce_sum_f64` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Redução cooperativa 256T soma FP64 em `.shared` puro |
| `scar_dev_coop_argmax_tiebreak_f32` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Template cooperativo `<Threads>` `(max_val, min_idx)` `NaN`-seguro em `.shared` puro (`128T` e `256T`) |
| `scar_dev_coop_tsallis15_bisect_fn_f64` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Template cooperativo genérico `<Threads, ScoreFn>` de bisseção FP64 $\tau^*$ `Tsallis-1.5` em `.shared` puro |
| `scar_dev_safe_cos_from_dots_f64` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Cosseno unitário seguro `dp / sqrt(k_norm_sq)` |
| `scar_dev_quant_clamped_rn` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Quantizador RNE clampado para Vernier/momento `UVV` |
| `SCAR_DEKKER_FAST_AMAX_LO_F32` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Piso `1.0e-3f` da faixa rápida sem reescala `2^E` no split Dekker-WMMA |
| `SCAR_DEKKER_FAST_AMAX_HI_F32` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Teto `16.0f` da faixa rápida sem reescala `2^E` no split Dekker-WMMA (`.cuh` + `scar_scientific_cuda.cu` + overlay `scar_b2b`) |
| `SCAR_DEKKER_FAST_EXP_HI` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Teto relativo `+4` (`2^4 = 16.0f`) do split Dekker-WMMA persistente ancorado |
| `SCAR_DEKKER_EXP_EMPTY_SENTINEL` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Sentinela `-1000` de expoente não-viesado para linhas/warps integralmente zero em Dekker-WMMA ancorado |
| `SCAR_DEKKER_MAX_REANCHORS` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Limite `3u` de re-ancoragens CTA-uniformes para cima por K-loop Dekker-WMMA |
| `SCAR_UVV_EXT_TILE_ROWS_MAX` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Teto `4096u` de linhas por tile UVV em arena externa (`1`-pass Titan `O<=3072`) |
| `SCAR_UVV_SPLITK_MIN_TOKENS` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Limiar `4096` de ativação Split-K |
| `scar_dev_f32_unbiased_exp` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Extrator exato de expoente IEEE-754 FP32 em normals e subnormals `[2^-149 .. FLT_MAX]` (`NaN->0`, `+-Inf->127`) |
| `scar_dev_dekker_check_upward_reanchor` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Detector CTA-uniforme em registradores puros de re-ancoragem para cima (`32x32` 4-warps e base do 8-warps) |
| `scar_dev_dekker_check_upward_reanchor8` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Detector CTA-uniforme 8-warps em registradores puros (`64x64x32` 256T `E8`/`Full`) delegando a `scar_dev_dekker_check_upward_reanchor` |
| `scar_dev_dekker_init_anchor_from_reg` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Inicializador único CTA-uniforme templated `<N, Threads>` via `scar_dev_coop{128,256}_reduce_amax_f32` (`32x32` e `64x64` `E8`/`Full`) |
| `scar_dev_dekker_row_scale_2e_anchored` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Política ancorada `2^E` `[2^-18, 16] * 2^base_exp` para Dekker-WMMA persistente (`32x32` e `64x64` `E8`/`Full`) |
| `scar_dev_dekker_pack_pair_u32` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Empacotador vetorizado hardware `half2` (`__float22half2_rn` `F2FP`) `(hi2, lo2)` |
| `scar_dev_dekker_join_u16_to_f32` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Inverso de `scar_dev_dekker_split_f32_to_u16`: reconstrói `float32` de `(hi16, lo16)` (`.cuh` + overlay `scar_b2b`) |
| `scar_dev_dekker_pack_reg16_impl` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Template único `<Anchored, Contig16>` sanitizado para `scar_dev_dekker_pack_reg16{_anchored}` |
| `scar_dev_dekker_pack_reg16_anchored` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Empacotador ancorado `32x64` templated `<Contig16>` delegando a `scar_dev_dekker_pack_reg16_impl` |
| `scar_dev_dekker_wmma_acc32x32_flush_persist` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Flush escalado `2^(acc_exp_a+acc_exp_b)` de acumuladores persistentes `32x32` (`re-anchor` + `finalize`) |
| `ScarDekkerSlice32x64` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | União POD `9,216 B` (`h.{hi,lo}[32][72]` / `f_stage[32][65]`) de `ScarDekkerWmmaSmem32x32K64` |
| `ScarDekkerWmmaSmem32x32K64` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Arena SMEM `22.73 KiB` (`23,280 B`) 16B-alinhada para `C[32,32] += A[32,64]@B[32,64]^T` |
| `scar_dev_dekker_row_scale_2e` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Política única fast-normal/extremo `2^E` por linha para empacotadores Dekker-WMMA não-ancorados (`32x32` padrão e `32x64`) |
| `scar_dev_dekker_split_f32_to_u16` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Split `2-Slice FP16 Dekker` `vs -> (hi, lo)` |
| `scar_dev_dekker_load_reg16` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Carregamento strided de 16 elementos de `ScarDekkerSlice32x64::f_stage` para `32x32` |
| `scar_dev_dekker_pack_reg16` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Split `2-Slice FP16 Dekker` de `reg16` para SMEM em `ScarDekkerSlice32x64` (`32x32` padrão e `Block-64` precond) |
| `scar_dev_dekker_wmma_mma_32x32_k64` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Laço interno `WMMA` `K=64` templated (`<IncludeLL, BExactHalf, SymmetricA>`) |
| `scar_dev_dekker_wmma_flush_32x32_k64_to_acc8` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Flush `32x32x64` exato `2^E` (`<BExactHalf, SymmetricA>`) para `double acc8[8]` (`32x32` padrão, fallback extremo persistente e `Block-64` precond) |
| `scar_dev_dekker_wmma_step_32x32_k64` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Passo `2-Slice FP16 Dekker-WMMA` `m16n16k16` warp-uniforme (`<SymmetricA>`, `IncludeLL=true`; `scar_scientific_cuda.cu` + overlay `scar_b2b`) |
| `ScarDekkerWmmaAcc32x32` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Acumulador persistente `32x32` `WMMA` + fallback exato `2^E` (`Newton–Schulz`, ternário `ga/gb/proj` e `MoS` `X@A_e^T` em overlay `scar_b2b`) |
| `SCAR_DEKKER_K32_SMEM_LDM` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Stride SMEM `40` 16B-alinhado para tiles FP16 `K=32` (`64x64` `E8`/`Full`, `32x64` e overlay `scar_b2b`) |
| `SCAR_DEKKER_TILE_64` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Largura `64u` do tile `64x64` (`e8_fwd`, `e8_bwd_dxrot`, `uvv_tile_grad`, `uvv_prepack` + `.cuh`) |
| `scar_dev_dekker_wmma_fold_hl_frag` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Fold único `c_hh += c_mid * 2^-11` em fragmentos acumuladores `WMMA` (`32x32`, `64x64` `E8`/`Fast`/`Full` e `32x64`, `.cuh` + overlay `scar_b2b`) |
| `ScarDekkerStage64x64E8` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | União POD `15,360 B` (`ab.{a_hi,a_lo,b_hi}` / `t_tmp[8][16][16]`) compartilhada por `ScarDekkerWmmaSmem64x64K32E8` e `ScarDekkerWmmaSmem64x64K32Fast` |
| `ScarDekkerWmmaSmem64x64K32E8` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Arena SMEM 2-estágios double-buffered `30.52 KiB` (`31,248 B`) para motor fallback exato `256T` `64x64x32` `E8` (`fwd_ext` + `bwd_ext`) |
| `ScarDekkerWmmaAcc64x64E8` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Acumuladores persistentes `1x2` `WMMA` (`c_hh[2]`, `c_lh[2]`, `32` regs) para fallback exato `64x64x32` `E8` (`fwd_ext` + `bwd_ext`) |
| `SCAR_DEKKER_FAST_EXP_LO` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Expoente mínimo `-18` (`2^-18`) da faixa rápida 2-slice Dekker (`row_scale_2e_anchored` e `SCAR_UVV_PREPACK_SLICE_RANGE_MAX`) |
| `ScarUvvPrepackLayout` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Layout 64B-alinhado dos sub-buffers pré-empacotados `UVV` incluindo `col_amax_off`/`col_inv_min_off` para Split-N 2-estágios |
| `ScarDekkerStage64x64Full` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Estágio POD `20.00 KiB` (`a_hi/a_lo/b_hi/b_lo`) |
| `scar_dev_dekker_wmma_mma_64x64_k32_e8` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Laço interno `1x2` `WMMA` `K=32` para motor `64x64x32` `E8` |
| `SCAR_E8_ROW_FLAG_ZERO` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Bit `0x01u` de linha nula/inativa em `d_row_flags` (`.cuh` + overlay `scar_b2b`) |
| `SCAR_E8_ROW_FLAG_PREPACKED` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Bit `0x02u` de linha pré-empacotada/pré-verificada `2^E` em `d_row_flags` (`.cuh` + overlay `scar_b2b`) |
| `ScarDekkerWmmaSmem64x64K32Fast` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Arena SMEM `30.00 KiB` (`30,720 B` união `st[2]`/`epi.{c_acc,xa_ep,b_u8,bp_h}` `+0 B` SMEM) para motor zero-spill `64x64x32` (`e8_fwd_prepack` + `e8_bwd_fast`) |
| `ScarDekkerWmmaAcc64x64Fast` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Acumulador `1x2` `WMMA` mínimo (`32` regs + `c_f64[16]` `< sm_70`) para motor zero-spill (`e8_fwd_prepack`, `e8_bwd_fast` e `uvv_tile_grad_prepack`) |
| `scar_dev_dekker_pack_64x32_slice_from_reg8` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Empacotador `uint4` (`STS.128`) + `half2` `64x32` row-major direto registrador->SMEM (`pack_a64x32_stage` e `pack_ab64x32`) |
| `ScarDekkerWmmaSmem32x64K32` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Arena SMEM `22.78 KiB` para `C[32,64] = L[32,32] @ R[32,64]` row-major (`Newton–Schulz apply` e `MoS bwd` `g_a`/`g_x`) |
| `scar_dev_dekker_wmma_fold_hll_frag` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Fold exato `c_hh += c_mid * 2^-11 + c_ll * 2^-22` de fragmentos WMMA (`flush_32x32` e `flush_16x64_exact`, `3×` em `.cuh`) |
| `SCAR_WY_WMMA_K16_LDM` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Stride `24u` (`16+8` halfs = `48 B`) 16B-alinhado e sem conflito de bancos para `ScarDekkerWmma16x64K16` |
| `ScarDekkerWmma16x64K16` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Arena SMEM `7.78 KiB` (`7,968 B`) 2-Slice FP16 `Dekker-WMMA` `16x64x16` para `Chunkwise WY` |
| `ScarDekkerWmmaAcc16x64` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Acumulador persistente `1x4` `WMMA` (`16x64`) + `acc8[8]` FP64 e âncora dinâmica `2^E` para `Chunkwise WY` |
| `scar_dev_dekker_wmma_acc16x64_flush_persist` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Flush persistente `<ResetFragments>` de `ScarDekkerWmmaAcc16x64` com unscale exato `2^(ea+eb)` |
| `scar_dev_dekker_wmma_step_16x64_k16_with_packed_a` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Passo `16x64x16` reutilizando `A` já empacotado com fallback exato `2^E` FP64 em extremos |
| `SCAR_DEKKER_FP16_SPLIT_SCALE` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Escala `2048.0f` do split `2-Slice FP16 Dekker-WMMA` |
| `SCAR_E8_ROW_FLAG_PREPACKED_1SLICE` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Bit `0x04u` autodescritivo de linha densa `1-slice FP16` |
| `scar_ptx_mma_m16n8k16_f32_f16` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | PTX `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (`sm_80+`) |
| `SCAR_E8_EPI_MAX_RFAST` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Teto `r_fast = 16` do staging low-rank em SMEM (`64x64` & `128x128`) |
| `SCAR_E8_EPI_XA_LDM` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Stride `33` (`r_tot + 1`) bank-conflict-free de `xa_ep` em SMEM |
| `SCAR_E8_EPI_B_U8_MAX` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Largura `8` bytes (`r_s/4`) de `b_u8` em SMEM |
| `scar_dev_coop256_reduce_max_f32` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Redução cooperativa `max_f32` 256T em `.shared` puro Law-6 |
| `scar_dev_coop256_reduce_sum_f32` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Redução cooperativa `sum_f32` 256T em `.shared` puro Law-6 |
| `scar_dev_coop256_reduce_amax_f32` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Redução cooperativa `amax_f32` 256T em `.shared` puro Law-6 |
| `scar_dev_coop256_argmax_tiebreak_f32` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Redução cooperativa determinística `argmax` + desempate por menor índice 256T em `.shared` puro Law-6 (`scar_dev_coop256_extract_top8_f64`, `k_qw4_tsallis15_stage1`) |
| `scar_dev_top8_insert_f32` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Inserção ordenada Top-8 em registradores por thread (`k_qw4_tsallis15_stage1`, `qw4_cu_top8_margin_tg_top8`) |

### Estado 2 — Uso Único em Header/Shader Compartilhado (`<= 1` consumidor ativo)

| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `scar_dev_isfinite_f64` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_f64_exponent` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_noble8_kronecker_dither` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_scache_ring_weights128_f32` | `native/src/core/cuda/scar_cuda_common.cuh` | Wrapper fino `128T` sobre `scar_dev_scache_ring_weights_warp_f32<128>`, overlay `scar_b2b` Ghost-Jump |
| `scar_dev_scache_biorth_weights128_f32` | `native/src/core/cuda/scar_cuda_common.cuh` | Wrapper fino `128T` sobre `scar_dev_scache_biorth_weights_warp_f32<128>`, overlay `scar_b2b` Ghost-Jump |
| `scar_dev_coop128_reduce_sum8_f64` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_goldenslice_project128_f32` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_proper_time_so2_rotate_block64_f32` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_tricompass_build128_f32` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_scache_ring_weights_warp_f32` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_scache_biorth_weights_warp_f32` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_warp_unit64_f32` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_warp_unit64_bwd_f32` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_wy_clamp_chunk_size` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_layer_rademacher_sign` | `native/src/core/cuda/scar_cuda_common.cuh` | Oráculo exclusivo de teste overlay `scar_b2b`, `0` chamadores de produção |
| `SCAR_VORONOI_DELTA_8BIT` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_E8_SUBUNIT_NORM_SQ_THRESH` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_MAX_STREAM_WORKSPACE_BYTES` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_unpack_s4_nibble` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_pack_s4_pair` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_uvv_mom_bounds` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_ternary_inv_sigma_f32` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_uvv_joint_e8_vernier4_min_mse` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_uvv_joint_e8_ms_vernier4_min_mse` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_MUON_DEFAULT_MOMENTUM` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_MUON_NS_DEFAULT_STEPS` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_UVV_GRAD_PRESCALE_AMAX_F32` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_FAST_SCAR_AP_SEED` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_uvv_vernier_bounds` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_e8_ms_shell_mul` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_warp32_rmix64_f64` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_CUDA_ATOMIC_GRAD_CAP_FRAC_F64` | `native/src/core/cuda/scar_cuda_common.cuh` | `1×` interno em `scar_dev_atomic_grad_cap_f64`; promover para Estado 1 no 2º uso direto |
| `SCAR_UVV_SPLITK_MAX_PARTS` | `native/src/core/cuda/scar_cuda_common.cuh` | `2×` interno em `scar_uvv_compute_split_k`; promover no 2º uso direto |
| `SCAR_UVV_SPLITK_TARGET_CTAS` | `native/src/core/cuda/scar_cuda_common.cuh` | `2×` interno em `scar_uvv_compute_split_k`; promover no 2º uso direto |
| `SCAR_UVV_SPLITK_MIN_TOKENS_PER_PART` | `native/src/core/cuda/scar_cuda_common.cuh` | `1×` em `scar_uvv_compute_split_k`; promover no 2º uso direto |
| `SCAR_UVV_PREPACK_SLICE_RANGE_MAX` | `native/src/core/cuda/scar_cuda_common.cuh` | `2^18 = 262144.0` derivado de `SCAR_DEKKER_FAST_EXP_LO`, `1×` em `scar_uvv_prepack_mat_t_kernel` |
| `ScarDekkerWmmaSmem64x64K32FullPrepack` | `native/src/core/cuda/scar_cuda_common.cuh` | `40.25 KiB` 2-estágios double-buffered para `scar_uvv_tile_grad_prepack_kernel`, `1×` consumidor |
| `SCAR_DEKKER_ANCHOR_ZERO_LO` | `native/src/core/cuda/scar_cuda_common.cuh` | `-4`, `1×` interno em `scar_dev_dekker_snap_anchor_exp`; promover no 2º uso direto |
| `SCAR_DEKKER_ANCHOR_ZERO_HI` | `native/src/core/cuda/scar_cuda_common.cuh` | `2`, `1×` interno em `scar_dev_dekker_snap_anchor_exp`; promover no 2º uso direto |
| `SCAR_UVV_EXT_WIDE_I_THRESH` | `native/src/core/cuda/scar_cuda_common.cuh` | `2048u`, limiar `max_plastic_I` para arena UVV de `4096` linhas 1-pass cobrindo Titan-1024/2048, overlay `scar_b2b` |
| `SCAR_UVV_EXT_MID_I_THRESH` | `native/src/core/cuda/scar_cuda_common.cuh` | `6144u`, limiar `max_plastic_I` para arena UVV intermediária de `2048` linhas cobrindo Giant `I=4608`, overlay `scar_b2b` |
| `SCAR_UVV_EXT_TILE_ROWS_WIDE_I` | `native/src/core/cuda/scar_cuda_common.cuh` | `512u`, teto fallback de linhas por tile UVV quando `max_plastic_I > SCAR_UVV_EXT_MID_I_THRESH`, overlay `scar_b2b` |
| `scar_dev_dekker_wmma_64x64_full_init` | `native/src/core/cuda/scar_cuda_common.cuh` | `1×` consumidor `scar_uvv_tile_grad_gemm_kernel`; promover no 2º GEMM Full `64x64` |
| `scar_dev_dekker_wmma_ext_64x64_k32_full_1x1` | `native/src/core/cuda/scar_cuda_common.cuh` | `1×` interno em `scar_dev_dekker_wmma_step_64x64_k32_full_presynced`; fallback baixo-registrador `1×1` |
| `scar_dev_dekker_wmma_merge_64x64_to_cacc` | `native/src/core/cuda/scar_cuda_common.cuh` | `3×` interno no motor Full `64x64`, `1×` kernel consumidor `scar_uvv_tile_grad_gemm_kernel` |
| `scar_dev_dekker_wmma_ext_64x64_k32_e8_1x1` | `native/src/core/cuda/scar_cuda_common.cuh` | `1×` interno no fallback `2^E` de `scar_dev_dekker_wmma_step_64x64_k32_e8` |
| `scar_dev_dekker_wmma_merge_64x64_e8_to_global` | `native/src/core/cuda/scar_cuda_common.cuh` | `1×` interno no re-anchor de `scar_dev_dekker_wmma_step_64x64_k32_e8` |
| `scar_dev_atomic_add_sat_f64_to_f32` | `native/src/core/cuda/scar_cuda_common.cuh` | `atomicCAS` saturante FP64->FP32 preservando `[-FLT_MAX, +FLT_MAX]` exato, `d_dbeta_out` em overlay `scar_b2b` |
| `ScarDekkerWmmaSmem64x64K32Full` | `native/src/core/cuda/scar_cuda_common.cuh` | `44.48 KiB` / `45,552 B` com união `u.tr.{a,b}[32][64]` XOR-swizzled `0` SMEM extra + `t_tmp[8]` disjunto, `1×` consumidor `scar_uvv_tile_grad_gemm_kernel` |
| `ScarDekkerWmmaAcc64x64Full` | `native/src/core/cuda/scar_cuda_common.cuh` | Acumuladores persistentes `1x2` `WMMA` `32` regs para motor Full `64x64`, `1×` consumidor `scar_uvv_tile_grad_gemm_kernel` |
| `scar_dev_dekker_pack_ab64x32_from_reg8` | `native/src/core/cuda/scar_cuda_common.cuh` | `1×` consumidor coalescido `scar_uvv_tile_grad_gemm_kernel`; promover no 2º GEMM Full `64x64` |
| `scar_dev_dekker_wmma_step_64x64_k32_full_presynced` | `native/src/core/cuda/scar_cuda_common.cuh` | Passo Full `64x64x32` pré-sincronizado para prefetch `LDG.128` sobreposto, `1×` consumidor `scar_uvv_tile_grad_gemm_kernel` |
| `scar_dev_dekker_wmma_64x64_full_finalize` | `native/src/core/cuda/scar_cuda_common.cuh` | `1×` consumidor `scar_uvv_tile_grad_gemm_kernel`; promover no 2º GEMM Full `64x64` |
| `scar_dev_dekker_pack_16x16_anchored` | `native/src/core/cuda/scar_cuda_common.cuh` | Empacotador interno `A[16,16]` com 3 shuffles para `16x64x16` `Dekker-WMMA`, `1×` em `.cuh` |
| `scar_dev_dekker_pack_64x16_anchored` | `native/src/core/cuda/scar_cuda_common.cuh` | Empacotador interno `B[64,16]` com 1 shuffle para `16x64x16` `Dekker-WMMA`, `1×` em `.cuh` |
| `scar_dev_dekker_wmma_flush_16x64_k16_exact` | `native/src/core/cuda/scar_cuda_common.cuh` | Fallback interno `2^E` FP64 por linha em extremos para `16x64x16` `Dekker-WMMA`, `1×` em `.cuh` |
| `scar_dev_coop128_reduce_max_f32` | `native/src/core/cuda/scar_cuda_common.cuh` | Overlay `scar_b2b` |
| `scar_dev_coop128_reduce_max_f64` | `native/src/core/cuda/scar_cuda_common.cuh` | Overlay `scar_b2b` |
| `SCAR_MUON_TRUST_REGION_REF_F32` | `native/src/core/cuda/scar_cuda_common.cuh` | `0.05f`, escala de referência da região de confiança por norma de gradiente no `Riemannian Muon`, overlay `scar_b2b` |
| `SCAR_DEKKER_FP16_INV_SCALE_SQ` | `native/src/core/cuda/scar_cuda_common.cuh` | `1/2048^2`, `1×` em `.cuh` |
| `SCAR_E8_RADIAL_BLK8_ACT_EPS` | `native/src/core/cuda/scar_cuda_common.cuh` | `1e-10`, piso de bloco-8 não-vácuo na guarda radial `E8`, overlay `scar_b2b` |
| `SCAR_E8_RADIAL_RMS_CEIL` | `native/src/core/cuda/scar_cuda_common.cuh` | Alias CUDA de `SCAR_E8_MS_RADIAL_RMS_CEIL = 1.80`, overlay `scar_b2b` |
| `scar_dev_atomic_max_f32` | `native/src/core/cuda/scar_cuda_common.cuh` | `atomicCAS` max FP32 em device, overlay `scar_b2b` |
| `scar_dev_fp16_mma_store_half64x64` | `native/src/core/cuda/scar_cuda_common.cuh` | Flush metade `64x64` -> `c_acc[64][64]`, `1×` em `scar_e8_vernier_bwd_dxrot_1slice_kernel` |
| `SCAR_CUDA_FP32_FAST_AMAX_F32` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_CUDA_FP32_FAST_AMIN_F32` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_atomic_grad_cap_f64` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_coop128_reduce_amax_f32` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_coop_tsallis15_bisect_f64` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_coop128_mgs2_row_orthonormalize_f32` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_UVV_SCALARS_COUNT` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_uvv_compute_split_k` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_clamp_active_rows` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_store_or_atomic_add_capped_f64_to_f32` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_dekker_wmma_acc32x32_finalize` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_dekker_wmma_64x64_e8_init` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_dekker_wmma_step_64x64_k32_e8` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_dekker_wmma_64x64_e8_finalize` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_L2_SWIZZLE_GROUP_E8_BWD` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_uvv_prepack_workspace_floats` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_e8_row_is_zero` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_dekker_wmma_64x64_fast_step_k32` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_dekker_wmma_64x64_fast_finalize` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_dekker_pack_l32x32_from_reg8` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_dekker_pack_r32x64_from_reg16` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_dekker_wmma_acc16x64_reset_phase` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_apply_rational_c1_ternary_row_common` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_coop64_reduce_sum_f32` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_coop256_extract_top8_f64` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `cuda_mos_grouped_2bit_bwd_accum` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_e8_tile_has_ext` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_uvv_tile_is_ext` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_E8_EPI_MAX_RS` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_CUDA_ATOMIC_GRAD_CAP_FRAC_MED_F64` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_CUDA_ATOMIC_GRAD_CAP_FRAC_HI_F64` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_scale_2step` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_coop128_reduce_sum_f32` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_pow2_clamped_f64` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_dekker_snap_anchor_exp` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_UVV_EXT_TILE_ROWS_MID_I` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_pow2_2step_neg_exp` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_dekker_wmma_step_32x32_k64_persist_reg` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_dekker_wmma_acc32x32_init` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_dekker_wmma_step_32x32_k64_persist` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_dekker_pack_a64x32_stage_from_reg8` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_dekker_wmma_64x64_e8_read_elem_f64` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_L2_SWIZZLE_GROUP_E8_FWD` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_L2_SWIZZLE_GROUP_UVV_GRAD` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_DEKKER_EXP_VALID_FLOOR` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_uvv_compute_prepack_layout` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_dekker_wmma_mma_64x64_k32_full` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_e8_row_is_prepacked` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_e8_tile64_has_ext` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_dekker_wmma_64x64_fast_init` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_dekker_wmma_exec_32x64_k32` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_dekker_wmma_acc16x64_init` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_dekker_wmma_step_16x64_k16_persist` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_dekker_wmma_acc16x64_finalize` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `cuda_mos_grouped_2bit_bwd_commit` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_e8_row_is_prepacked_1slice` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_pack_1slice_f32_8_to_u4` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_E8_EPI_MAX_RTOT` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |

### Estado 3 — Dívida DRY Aberta

- **0 itens.**
