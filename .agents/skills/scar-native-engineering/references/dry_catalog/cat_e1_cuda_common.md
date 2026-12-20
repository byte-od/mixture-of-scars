# Categoria E1 — Reduções Cooperativas, Primitivas & Helpers `CUDA` (`scar_cuda_common.cuh`)

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `E1`** · **`167` Estado 1 + `52` Estado 2 = `219` símbolos (`0` Estado 3)**

## Categoria E1 — Reduções Cooperativas, Primitivas & Helpers `CUDA` (`scar_cuda_common.cuh`)

### Estado 1 — Canônico Compartilhado (Reuso Obrigatório, Zero Bypass)
| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `SCAR_CUDA_CHECK` | `native/src/cuda/scar_cuda_common.cuh` | CUDA Host | Checagem fail-closed de `cudaError_t` com diagnóstico |
| `SCAR_CUDA_FP32_FAST_AMAX_F32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Teto `1.0e6f` do caminho rápido FP32 com fallback exato FP64 em extremos (`e8_substrate.cu`, `cayley_mos_grouped.cu`) |
| `SCAR_CUDA_FP32_FAST_AMIN_F32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Piso `1.0e-6f` anti-subnormal do caminho rápido FP32 com fallback exato FP64 (`cayley_mos_grouped.cu`) |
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
| `scar_dev_coop_tsallis15_bisect_fn_f64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Template cooperativo genérico `<Threads, ScoreFn>` de bisseção FP64 $\tau^*$ `Tsallis-1.5` em `.shared` puro (`scar_dev_coop_tsallis15_bisect_f64` + `scar_dev_coop128_ghost_select_qmc_u32`) |
| `scar_dev_coop_tsallis15_bisect_f64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Template cooperativo `<Threads>` de bisseção FP64 $\tau^*$ `Tsallis-1.5` em `.shared` puro delegando a `scar_dev_coop_tsallis15_bisect_fn_f64` (`128T` e `256T`) |
| `scar_dev_safe_cos_from_dots_f64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Cosseno unitário seguro `dp / sqrt(k_norm_sq)` |
| `scar_dev_quant_clamped_rn` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Quantizador RNE clampado para Vernier/momento `UVV` |
| `scar_dev_coop128_mgs2_row_orthonormalize_f32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Ortonormalização cooperativa 128T `MGS2` em `.shared` puro |
| `scar_dev_pow2_clamped_f64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Wrapper CUDA device de `scar_pow2_clamped_f64` (`scale_2step`, `fwd`) |
| `SCAR_DEKKER_FAST_AMAX_LO_F32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Piso `1.0e-3f` da faixa rápida sem reescala `2^E` no split Dekker-WMMA (`2×` em `.cuh` + `scar_scientific_cuda.cu`) |
| `SCAR_DEKKER_FAST_AMAX_HI_F32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Teto `16.0f` da faixa rápida sem reescala `2^E` no split Dekker-WMMA (`3×` em `.cuh` + `scar_scientific_cuda.cu` + `e8_substrate.cu`) |
| `SCAR_DEKKER_FAST_EXP_HI` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Teto relativo `+4` (`2^4 = 16.0f`) do split Dekker-WMMA persistente ancorado |
| `SCAR_DEKKER_EXP_EMPTY_SENTINEL` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Sentinela `-1000` de expoente não-viesado para linhas/warps integralmente zero em Dekker-WMMA ancorado |
| `SCAR_DEKKER_MAX_REANCHORS` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Limite `3u` de re-ancoragens CTA-uniformes para cima por K-loop Dekker-WMMA |
| `scar_dev_dekker_snap_anchor_exp` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Política única zero-snap `[-4, +2] -> 0` para expoentes ancorados Dekker-WMMA (`scar_cuda_common.cuh` + `e8_substrate.cu`) |
| `scar_warp_reduce_sum_u32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Redução warp-level soma `uint32_t` via `__shfl_xor_sync` (`scar_dev_warp0_accum_flips` + `scar_uvv_commit_vernier_crystal_kernel` em `e8_substrate.cu`) |
| `SCAR_UVV_EXT_TILE_ROWS_MAX` | `native/src/cuda/scar_cuda_common.cuh` | CUDA C++20 | Teto `4096u` de linhas por tile UVV em arena externa (`1`-pass Titan `O<=3072`; `e8_substrate.cu` + `uvv_titan_engine.cu`) |
| `SCAR_UVV_EXT_TILE_ROWS_MID_I` | `native/src/cuda/scar_cuda_common.cuh` | CUDA C++20 | Teto intermediário `2048u` de linhas por tile UVV para `2048 < max_I <= 6144` ou `max_P >= 65536` (`uvv_titan_engine.cu`) |
| `SCAR_UVV_SCALARS_COUNT` | `native/src/cuda/scar_cuda_common.cuh` | CUDA C++20 | Comprimento `8u + (SCAR_UVV_EXT_TILE_ROWS_MAX >> 5)` (`136u`) do buffer `d_scalars` de reduções por tile UVV (`e8_substrate.cu`) |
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
| `ScarUvvPrepackLayout` | `native/src/cuda/scar_cuda_common.cuh` | CUDA Host | Layout 64B-alinhado dos sub-buffers pré-empacotados `UVV` incluindo `col_amax_off`/`col_inv_min_off` para Split-N 2-estágios (`scar_uvv_compute_prepack_layout`, `scar_uvv_prepack_workspace_floats`, `e8_substrate.cu`) |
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
| `ScarDekkerWmmaSmem64x64K32Fast` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Arena SMEM `30.00 KiB` (`30,720 B` união `st[2]`/`epi.{c_acc,xa_ep,b_u8,bp_h}` `+0 B` SMEM) para motor zero-spill `64x64x32` (`e8_fwd_prepack` + `e8_bwd_fast`) |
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
| `scar_dev_coop64_reduce_sum_f32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Redução cooperativa 64T soma FP32 em `.shared` puro (`13×` em `cayley_mos_grouped.cu` + `e8_substrate.cu`) |
| `SCAR_NS_SPLITK_MAX_PARTS` | `native/src/cuda/scar_cuda_common.cuh` | CUDA Host/Device | Teto `4` de partições `gridDim.y` Split-K `Newton–Schulz` (`e8_substrate.cu`) |
| `SCAR_MUON_NS_A` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Coeficiente cúbico `a = 3.4445` de `Newton–Schulz` `Riemannian Muon` (`5×` em `e8_substrate.cu`) |
| `SCAR_DEKKER_FP16_SPLIT_SCALE` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Escala `2048.0f` do split `2-Slice FP16 Dekker-WMMA` (`3×` em `.cuh`) |
| `scar_dev_top8_insert_f32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Insertion-sort descendente por thread dos `Top-8` logits `m_8` (fwd & bwd em `uvv_titan_engine.cu`) |
| `scar_dev_coop256_extract_top8_f64` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Extrator cooperativo 256T `Top-8` (`top1`, `topk`, `sum_topk`) em `.shared` puro (fwd & bwd em `uvv_titan_engine.cu`) |
| `scar_dev_decode_tri_pair` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Decodificador triangular genérico `<StrictLower, IdxT, OutT>` (`4×` em `scache_uscar_rrr.cu`: WY + Biorth) |
| `scar_dev_coop_tsallis15_select_qmc_u32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA `sm_75..120` | Seletor cooperativo `<128/256>` FP64 `Tsallis-1.5 + Noble-8 QMC` em `.shared` puro (zero `argmax`; `frontend_f2_scouts.cu` + `scar_dev_coop128_ghost_select_qmc_u32`) |
| `SCAR_CUDA_CYCLE_CHUNK_PULSES_DEFAULT` | `native/src/cuda/scar_cuda_common.cuh` | CUDA Host | Orçamento padrão `4096u` de pulsos por chunk nos Estágios 4 & 7 (`M5.14a`, `scar_cuda_common.cuh` + `uvv_titan_engine.cu` + `test_titan_cuda.cu`) |
| `scar_cuda_effective_cycle_chunk_pulses` | `native/src/cuda/scar_cuda_common.cuh` | CUDA Host | Normalizador fail-closed de tamanho efetivo de chunk `min(max_P, req ? req : 4096u)` (`uvv_titan_engine.cu` + `test_titan_cuda.cu`) |
| `cuda_mos_grouped_2bit_bwd_accum` | `native/src/cuda/scar_cuda_common.cuh` | CUDA Host | Acumulador `MoS 2-bit` por pulse-chunk com guarda `cap_denom_mult` e `d_N_active` (`cayley_mos_grouped.cu` + `uvv_titan_engine.cu` + `test_titan_cuda.cu`) |
| `cuda_mos_grouped_2bit_bwd_commit` | `native/src/cuda/scar_cuda_common.cuh` | CUDA Host | Commit único pós-chunk `C^1 2-bit` sobre `d_ecnt_tot` e `d_mos_gq` (`cayley_mos_grouped.cu` + `uvv_titan_engine.cu` + `test_titan_cuda.cu`) |
| `SCAR_E8_ROW_FLAG_PREPACKED_1SLICE` | `native/src/cuda/scar_cuda_common.cuh` | CUDA | Bit `0x04u` autodescritivo de linha densa `1-slice FP16` (Wave 7B-1) |
| `SCAR_FP16_1SLICE_RANGE_MAX` | `native/src/cuda/scar_cuda_common.cuh` | CUDA | Contraste `2^11` (`2048.0`) com fallback Zero-Sync para Dekker 2-slice |
| `scar_dev_e8_row_is_prepacked_1slice` | `native/src/cuda/scar_cuda_common.cuh` | CUDA | Predicado bit `0x04u` em `lowrank_proj`/`e8_fwd_ext` |
| `scar_dev_zero_tile_256t` | `native/src/cuda/scar_cuda_common.cuh` | CUDA | Zera tile `<TileM, TileN>` (`64x64`/`128x64`/`128x128`/`64x128`) em 256T |
| `scar_dev_e8_tile_has_ext` | `native/src/cuda/scar_cuda_common.cuh` | CUDA | Predicado uniforme CTA `<64|128>` de fallback `EXT` (partição XOR) |
| `scar_dev_uvv_tile_is_ext` | `native/src/cuda/scar_cuda_common.cuh` | CUDA | Partição XOR exata `<64|128>` de `uvv_tile_grad` 1-slice vs fallback |
| `scar_dev_pack_1slice_f32_8_to_u4` | `native/src/cuda/scar_cuda_common.cuh` | CUDA | Empacotador 8 floats -> `uint4` 1-slice FP16 (`__float22half2_rn` em `sm_70+`) |
| `scar_dev_cp_async_cg_16b_zero` | `native/src/cuda/scar_cuda_common.cuh` | CUDA | Cópia assíncrona 16B `cp.async.cg` predicada com zero-fill em `.shared` |
| `scar_dev_cp_async_commit_group` | `native/src/cuda/scar_cuda_common.cuh` | CUDA | Commit de grupo `cp.async` (`sm_80+` NVCC, no-op em fallback) |
| `scar_dev_cp_async_wait_group` | `native/src/cuda/scar_cuda_common.cuh` | CUDA | Espera `cp.async.wait_group<N>` com barreira `"memory"` (`sm_80+`) |
| `scar_ptx_mma_m16n8k16_f32_f16` | `native/src/cuda/scar_cuda_common.cuh` | CUDA | PTX `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (`sm_80+`) |
| `ScarFp16Stage128xNK32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA | Estágio SMEM `128xTileN x K=32` 1-slice FP16 (`ldm=40`, 16B-alinhado) |
| `ScarFp16MmaSmem128x128K32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA | SMEM 2-estágios `40.0 KiB` + união `epi` (`+0 B`) |
| `ScarFp16MmaAcc32xN` | `native/src/cuda/scar_cuda_common.cuh` | CUDA | Acumuladores `32xWarpN` (`mma` regs em `sm_80+`, `wmma` em `sm_70..75`) |
| `scar_dev_fp16_mma_acc_init` | `native/src/cuda/scar_cuda_common.cuh` | CUDA | Inicializador zero de `ScarFp16MmaAcc32xN<WarpN>` |
| `scar_dev_fp16_mma_step_32xN_k32` | `native/src/cuda/scar_cuda_common.cuh` | CUDA | Passo `32xWarpN x K=32` 1-slice (`ldmatrix`+`mma` / `wmma` / FP64) |
| `scar_dev_fp16_mma_for_each_elem_32xN` | `native/src/cuda/scar_cuda_common.cuh` | CUDA | Epílogo direto em registradores (`sm_80+`) ou `t_tmp` (`sm_70..75`) |
| `SCAR_E8_EPI_MAX_RS` | `native/src/cuda/scar_cuda_common.cuh` | CUDA | Teto `r_s = 32` do staging low-rank em SMEM (`64x64` & `128x128`) |
| `SCAR_E8_EPI_MAX_RFAST` | `native/src/cuda/scar_cuda_common.cuh` | CUDA | Teto `r_fast = 16` do staging low-rank em SMEM (`64x64` & `128x128`) |
| `SCAR_E8_EPI_MAX_RTOT` | `native/src/cuda/scar_cuda_common.cuh` | CUDA | Teto `r_tot = 32` do staging low-rank em SMEM (`64x64` & `128x128`) |
| `SCAR_E8_EPI_XA_LDM` | `native/src/cuda/scar_cuda_common.cuh` | CUDA | Stride `33` (`r_tot + 1`) bank-conflict-free de `xa_ep` em SMEM |
| `SCAR_E8_EPI_B_U8_MAX` | `native/src/cuda/scar_cuda_common.cuh` | CUDA | Largura `8` bytes (`r_s/4`) de `b_u8` em SMEM |

### Estado 2 — Uso Único (`<= 1` uso direto ou `1` TU local, Alvo de Promoção Definido)
| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `scar_dev_coop128_ghost_select_qmc_u32` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (seletor `128T` `Ghost-Jump` penalizado `Tsallis-1.5 + Noble-8 QMC`, `1×` em `uvv_titan_engine.cu`; promover para Estado 1 no 2º consumidor) |
| `scar_dev_tri_half_u64` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`n*(n+1)/2` sem overflow `u64` até `6074000999ULL`, interno em `scar_dev_decode_tri_pair`; promover para Estado 1 no 2º consumidor) |
| `SCAR_CUDA_ATOMIC_GRAD_CAP_FRAC_F64` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`1×` interno em `scar_dev_atomic_grad_cap_f64`; promover para Estado 1 no 2º uso direto) |
| `SCAR_UVV_SPLITK_MAX_PARTS` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`2×` interno em `scar_uvv_compute_split_k`; promover no 2º uso direto) |
| `SCAR_UVV_SPLITK_TARGET_CTAS` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`2×` interno em `scar_uvv_compute_split_k`; promover no 2º uso direto) |
| `SCAR_UVV_SPLITK_MIN_TOKENS_PER_PART` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`1×` em `scar_uvv_compute_split_k`; promover no 2º uso direto) |
| `SCAR_NS_SPLITK_MIN_DIM` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`1024`, dimensão mínima `D` para ativar Split-K no Gram `Newton–Schulz`, `1×` em `scar_cuda_launch_ns_tile32_steps`) |
| `SCAR_NS_SPLITK_MAX_TILES` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`64`, teto de tiles `32`-linhas para Split-K `Newton–Schulz`, `1×` em `scar_cuda_launch_ns_tile32_steps`) |
| `SCAR_NS_SPLITK_TARGET_CTAS` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`128`, meta de CTAs em `A100/H100` para Split-K `Newton–Schulz`, `1×` em `scar_cuda_launch_ns_tile32_steps`) |
| `SCAR_NS_SPLITK_MIN_DIM_PER_PART` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`256`, colunas mínimas por partição Split-K `Newton–Schulz`, `1×` em `scar_cuda_launch_ns_tile32_steps`) |
| `SCAR_UVV_PREPACK_SLICE_RANGE_MAX` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`2^18 = 262144.0` derivado de `SCAR_DEKKER_FAST_EXP_LO`, `1×` em `scar_uvv_prepack_mat_t_kernel`) |
| `ScarDekkerWmmaSmem64x64K32FullPrepack` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`40.25 KiB` 2-estágios double-buffered para `scar_uvv_tile_grad_prepack_kernel`, `1×` consumidor) |
| `SCAR_DEKKER_ANCHOR_ZERO_LO` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`-4`, `1×` interno em `scar_dev_dekker_snap_anchor_exp`; promover no 2º uso direto) |
| `SCAR_DEKKER_ANCHOR_ZERO_HI` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`2`, `1×` interno em `scar_dev_dekker_snap_anchor_exp`; promover no 2º uso direto) |
| `SCAR_UVV_EXT_WIDE_I_THRESH` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`2048u`, limiar `max_plastic_I` para arena UVV de `4096` linhas 1-pass cobrindo Titan-1024/2048, `1×` em `uvv_titan_engine.cu`) |
| `SCAR_UVV_EXT_MID_I_THRESH` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`6144u`, limiar `max_plastic_I` para arena UVV intermediária de `2048` linhas cobrindo Giant `I=4608`, `1×` em `uvv_titan_engine.cu`) |
| `SCAR_UVV_EXT_TILE_ROWS_WIDE_I` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`512u`, teto fallback de linhas por tile UVV quando `max_plastic_I > SCAR_UVV_EXT_MID_I_THRESH`, `1×` em `uvv_titan_engine.cu`) |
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
| `scar_dev_dekker_pack_16x16_anchored` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (empacotador interno `A[16,16]` com 3 shuffles para `16x64x16` `Dekker-WMMA`, `1×` em `.cuh`) |
| `scar_dev_dekker_pack_64x16_anchored` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (empacotador interno `B[64,16]` com 1 shuffle para `16x64x16` `Dekker-WMMA`, `1×` em `.cuh`) |
| `scar_dev_dekker_wmma_flush_16x64_k16_exact` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (fallback interno `2^E` FP64 por linha em extremos para `16x64x16` `Dekker-WMMA`, `1×` em `.cuh`) |
| `scar_cuda_ptr_is_device_or_managed` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`1×` interno em `scar_cuda_ptr_is_device_aligned`; promover para Estado 1 no 2º uso direto) |
| `scar_dev_coop128_reduce_max_f32` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`1×` em `uvv_titan_engine.cu`; promover para Estado 1 no 2º consumidor) |
| `scar_dev_coop128_reduce_max_f64` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`1×` em `uvv_titan_engine.cu`; promover para Estado 1 no 2º consumidor) |
| `scar_dev_coop256_reduce_max_f32` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`1×` em `frontend_f2_scouts.cu`; promover para Estado 1 no 2º consumidor) |
| `scar_dev_coop64_reduce_amax_f64` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (pré-alocado em `.shared` puro para novos kernels 64T) |
| `scar_dev_coop64_reduce_max_f64` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (pré-alocado em `.shared` puro para novos kernels 64T) |
| `scar_dev_coop256_reduce_sum_f32` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (pré-alocado em `.shared` puro para novos kernels 256T) |
| `scar_dev_coop256_reduce_max_f64` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (pré-alocado em `.shared` puro para novos kernels 256T) |
| `scar_dev_coop256_reduce_amax_f64` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (pré-alocado em `.shared` puro para novos kernels 256T) |
| `SCAR_MUON_TRUST_REGION_REF_F32` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`0.05f`, escala de referência da região de confiança por norma de gradiente no `Riemannian Muon`, `1×` em `e8_substrate.cu`) |
| `SCAR_MUON_NS_B` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`-4.7750`, coeficiente `b` de `Newton–Schulz`, `1×` em `e8_substrate.cu`) |
| `SCAR_MUON_NS_C` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`2.0315`, coeficiente `c` de `Newton–Schulz`, `1×` em `e8_substrate.cu`) |
| `SCAR_DEKKER_FP16_INV_SCALE_SQ` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`1/2048^2`, `1×` em `.cuh`) |
| `SCAR_E8_RADIAL_BLK8_ACT_EPS` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`1e-10`, piso de bloco-8 não-vácuo na guarda radial `E8`, `1×` em `e8_substrate.cu`) |
| `SCAR_E8_RADIAL_RMS_CEIL` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (alias CUDA de `SCAR_E8_MS_RADIAL_RMS_CEIL = 1.80`, `1×` em `e8_substrate.cu`) |
| `scar_dev_atomic_max_f32` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`atomicCAS` max FP32 em device, `1×` em `uvv_titan_engine.cu`) |
| `scar_cuda_verbose_err_enabled` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (flag cacheada de log detalhado de erro CUDA, `1×` em `.cuh`) |
| `scar_ptx_ldmatrix_x4_a16x16` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`ldmatrix.x4` A 16x16 `sm_80+`, `1×` interno em `scar_dev_fp16_mma_step_32xN_k32`) |
| `scar_ptx_ldmatrix_x4_b16x16` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (`ldmatrix.x4` B 16x16 `sm_80+`, `1×` interno em `scar_dev_fp16_mma_step_32xN_k32`) |
| `scar_dev_fp16_mma_store_half64x64` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (flush metade `64x64` -> `c_acc[64][64]`, `1×` em `scar_e8_vernier_bwd_dxrot_1slice_kernel`) |
| `ScarFp16MmaSmem128x64K32` | `native/src/cuda/scar_cuda_common.cuh` | Já em `.cuh` (SMEM 2-estágios `30.0 KiB` + `c_acc[64][64]` `+0 B`, `1×` em `scar_e8_vernier_bwd_dxrot_1slice_kernel`) |

### Estado 3 — Dívida DRY Aberta
- **0 itens.**
