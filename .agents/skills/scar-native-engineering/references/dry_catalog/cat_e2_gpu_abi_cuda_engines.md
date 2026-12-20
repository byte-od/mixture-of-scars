# Categoria E2 — Structs ABI GPU (`scar_gpu_abi_structs.inc`) & Motores/Kernels `CUDA` (`src/cuda/*.cu`)

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `E2`** · **`36` Estado 1 + `110` Estado 2 = `146` símbolos (`0` Estado 3)**

## Categoria E2 — Structs ABI GPU (`scar_gpu_abi_structs.inc`) & Motores/Kernels `CUDA` (`src/cuda/*.cu`)

### Estado 1 — Canônico Compartilhado (Reuso Obrigatório, Zero Bypass)
| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `ScarGpuIndirectArgs` | `native/include/scar_gpu_abi_structs.inc` | ObjC++ / MSL | Despacho indireto GPU (`12B`, `static_assert`) |
| `ScarGpuFrontendParams` | `native/include/scar_gpu_abi_structs.inc` | ObjC++ / MSL | ABI Frontend + `F2 CSR` (`48B`) |
| `ScarGpuGemmParams` | `native/include/scar_gpu_abi_structs.inc` | ObjC++ / MSL | ABI GEMM `E8+Ternário` (`32B`) |
| `ScarGpuGemmPreMeta` | `native/include/scar_gpu_abi_structs.inc` | ObjC++ / MSL | ABI metadados por linha do pré-estágio 1-TG GEMM `2^E` (`16B`, `static_assert`) |
| `ScarGpuBusParams` | `native/include/scar_gpu_abi_structs.inc` | ObjC++ / MSL | ABI `SCache` + `WY` + `Biorth` (`96B`) |
| `ScarGpuFlowPrepParams` | `native/include/scar_gpu_abi_structs.inc` | ObjC++ / MSL | ABI preparação de condicionamento de fluxo (`32B`) |
| `ScarGpuCayleyMosParams` | `native/include/scar_gpu_abi_structs.inc` | ObjC++ / MSL | ABI `Cayley–Woodbury + MoS` (`48B`) |
| `ScarGpuMixerParams` | `native/include/scar_gpu_abi_structs.inc` | ObjC++ / MSL | ABI `BlockCayley` harmonic mixer (`16B`) |
| `ScarGpuHeadParams` | `native/include/scar_gpu_abi_structs.inc` | ObjC++ / MSL | ABI `SphericalCapSimplexHead` (`32B`) |
| `ScarGpuPoint3DParams` | `native/include/scar_gpu_abi_structs.inc` | ObjC++ / MSL | ABI `PointScarFlow 3D` (`32B`) |
| `ScarGpuUscarQueryParams` | `native/include/scar_gpu_abi_structs.inc` | ObjC++ / MSL | ABI consulta $\mathcal{O}(1)$ `.uscar v2` (`32B`) |
| `ScarGpuGjCayleyParams` | `native/include/scar_gpu_abi_structs.inc` | ObjC++ / MSL | ABI `Cayley` no `Ghost-Jump` (`32B`) |
| `ScarGpuGhostJumpParams` | `native/include/scar_gpu_abi_structs.inc` | ObjC++ / MSL | ABI `VirtualGhostJumpDelta` (`128B`, inclui `enable_scache_mh`) |
| `ScarGpuUScarBucketDir` | `native/include/scar_gpu_abi_structs.inc` | C11 / ObjC++ / CUDA / MSL | Diretório único de bucket `.uscar v2` (`64B`, typedef `UScarBucketDirEntry`) |
| `ScarGpuUScarMeta` | `native/include/scar_gpu_abi_structs.inc` | C11 / ObjC++ / CUDA / MSL | Metadado único de cartucho `.uscar v2` (`64B`, typedef `UScarCartridgeMeta`) |
| `ScarGpuSci2DGatherParams` | `native/include/scar_gpu_abi_structs.inc` | C11 / ObjC++ / CUDA / MSL | ABI gather $\mathcal{O}(1)$ `SC2DSCAR v2` (`96B`) |
| `ScarGpuSci2DQuantParams` | `native/include/scar_gpu_abi_structs.inc` | C11 / ObjC++ / CUDA / MSL | ABI batch Block-64 quantize `SC2DSCAR v2` (`32B`) |
| `ScarGpuSci2DEncPrepParams` | `native/include/scar_gpu_abi_structs.inc` | C11 / ObjC++ / CUDA / MSL | ABI preparação/Ruiz/pad64 de encode `SC2DSCAR v2` (`32B`, `Metal` + `CUDA`) |
| `ScarGpuSci2DEncRecParams` | `native/include/scar_gpu_abi_structs.inc` | C11 / ObjC++ / CUDA / MSL | ABI reconstrução `rec_bits` para spikes CSR de encode `SC2DSCAR v2` (`32B`, `Metal` + `CUDA`) |
| `ScarGpuNdGramParams` | `native/include/scar_gpu_abi_structs.inc` | C11 / ObjC++ / CUDA / MSL | ABI Gram espectral 3D `SCARNDv1` (`32B`, `Metal` + `CUDA`) |
| `ScarGpuNdSynthParams` | `native/include/scar_gpu_abi_structs.inc` | C11 / ObjC++ / CUDA / MSL | ABI síntese 3D Tucker, `NAN_FIBER`, `POPCNT_NANMASK` & spikes3d `SCARNDv1` (`48B`) |
| `ScarGpuNdProjParams` | `native/include/scar_gpu_abi_structs.inc` | C11 / ObjC++ / CUDA / MSL | ABI projeção espectral Tucker 3D `SCARNDv1` (`16B`) |
| `ScarGpuNd3DSpike` | `native/include/scar_gpu_abi_structs.inc` | C11 / ObjC++ / CUDA / MSL | Registro único de spike 3D (`8B`, `flat_idx` + `exact_bits`) em `SCARNDv1` (Metal + CUDA) |
| `ScarGpuZarrPatchEntryU64` | `native/include/scar_gpu_abi_structs.inc` | C11 / ObjC++ / CUDA / MSL | Registro único de patch exato 64-bit (`16B`, typedef `ScarZarrPatchEntryU64`) em `SZR6 v2` (C99 + Metal + CUDA) |
| `ScarZarrPatchEntryU64` | `native/include/scar_scientific_codec.h` | C11 / C++20 / CUDA | Typedef canônico para `ScarGpuZarrPatchEntryU64` (`16B`, zero struct privada em C99) |
| `ScarGpuSzr6UnpackParams` | `native/include/scar_gpu_abi_structs.inc` | C11 / ObjC++ / CUDA / MSL | ABI unpack 14-dtype & patches `SZR6 v2` (`32B`) |
| `ScarGpuObliqueProjParams` | `native/include/scar_gpu_abi_structs.inc` | ObjC++ / MSL | ABI projetor oblíquo `Behrens–Scharf` em GPU (`16B`) |
| `ScarGpuBlockGemvParams` | `native/include/scar_gpu_abi_structs.inc` | C11 / C++20 / CUDA / MSL | ABI `64B` Block-GEMV estendido `SC2DSCAR v2` (`scar_scientific_codec.h` + `scar_qw4_engine_cpu.c` + `scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `ScarGpuMoeRouteParams` | `native/include/scar_gpu_abi_structs.inc` | C11 / C++20 / CUDA / MSL | ABI `32B` roteamento MoE Top-K `<= 8` `Tsallis-1.5` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `ScarGpuDeltaNetStepParams` | `native/include/scar_gpu_abi_structs.inc` | C11 / C++20 / CUDA / MSL | ABI `48B` passo recorrente `Gated DeltaNet` $\mathcal{O}(1)$ zero-`eps` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `ScarGpuEngramFuseParams` | `native/include/scar_gpu_abi_structs.inc` | C11 / C++20 / CUDA / MSL | ABI `32B` fusão Layer-1 PLE/Engram `SCARENG1` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `ScarGpuQw4SampleParams` | `native/include/scar_gpu_abi_structs.inc` | C11 / C++20 / CUDA / MSL | ABI `32B` amostragem `Tsallis-1.5` + `0xFFFFFFFFu` vácuo + `Noble-8 QMC` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `ScarGpuMoeExpertSlot` | `native/include/scar_gpu_abi_structs.inc` | C11 / C++20 / CUDA / MSL | ABI `80B` slot pré-indexado de especialista em `LayerMoESlab` para despacho GPU-only Zero-Sync (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `ScarGpuQw4ScacheParams` | `native/include/scar_gpu_abi_structs.inc` | C11 / C++20 / CUDA / MSL | ABI `64B` passo `SCache MH` $\mathcal{O}(1)$ transplantado (`W_fast` + `SlidingRing` + `BiorthDualWheel`, `scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `ScarGpuQw4HcParams` | `native/include/scar_gpu_abi_structs.inc` | C11 / C++20 / CUDA / MSL | ABI `32B` mistura Hyper-Connections `hc_count=4` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `ScarGpuQw4ElemParams` | `native/include/scar_gpu_abi_structs.inc` | C11 / C++20 / CUDA / MSL | ABI `32B` unificada para `2^E` RMS, porta $C^1$, residual, acumulação MoE e acabamento SCache (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |

### Estado 2 — Uso Único (`<= 1` uso direto ou `1` TU local, Alvo de Promoção Definido)
| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `scar_dev_mos_eval_chunk_norms_128` | `native/src/cuda/cayley_mos_grouped.cu` | `native/src/cuda/scar_cuda_common.cuh` (normas de bloco de postos `MoS` `<= 32`, `3×` local em `cayley_mos_grouped.cu`) |
| `scar_dev_mos_load_chunk_meta_128` | `native/src/cuda/cayley_mos_grouped.cu` | `native/src/cuda/scar_cuda_common.cuh` (carregador de metadados de 32 tokens `MoS`, `2×` local em `cayley_mos_grouped.cu`) |
| `scar_dev_mos_stage_ub_tile_128` | `native/src/cuda/cayley_mos_grouped.cu` | `native/src/cuda/scar_cuda_common.cuh` (staging 64-col `u_unit`/`b_unit` `MoS`, `1×` local em `cayley_mos_grouped.cu`) |
| `scar_dev_mos_wmma_proj_a_32x32` | `native/src/cuda/cayley_mos_grouped.cu` | `native/src/cuda/scar_cuda_common.cuh` (projeção `WMMA` `X@A_e^T` compartilhada por `MoS` `fwd`/`bwd`, `4×` local em `cayley_mos_grouped.cu`) |
| `scar_dev_cayley_gj128_f64` | `native/src/cuda/cayley_mos_grouped.cu` | `native/src/cuda/scar_cuda_common.cuh` (solver Gauss–Jordan FP64 cooperativo 128T `.shared`-puro `n <= 48`, `3×` local em `cayley_mos_grouped.cu`) |
| `scar_dev_mos_uv_rank_base` | `native/src/cuda/cayley_mos_grouped.cu` | `native/src/cuda/scar_cuda_common.cuh` (indexador Zero-Copy strided `U/V` MoS compartilhado por `exec_fwd` e `accum_bwd`, `6×` local em `cayley_mos_grouped.cu`) |
| `scar_mos_validate_uv_stride` | `native/src/cuda/cayley_mos_grouped.cu` | `native/src/cuda/scar_cuda_common.cuh` (validador fail-closed `-2` de stride/offset Zero-Copy MoS, `2×` local em `cayley_mos_grouped.cu`) |
| `scar_dev_mos_topk_insert` | `native/src/cuda/cayley_mos_grouped.cu` | `native/src/cuda/scar_cuda_common.cuh` (inserção determinística Top-K MoS `(eff DESC, e ASC)` NaN-safe, `3×` local em `cayley_mos_grouped.cu`) |
| `scar_mos_compute_adaptive_gy` | `native/src/cuda/cayley_mos_grouped.cu` | `native/src/cuda/scar_cuda_common.cuh` (seletor adaptativo compacto de `grid.y` MoS fwd/bwd com `gy=1` persistente para `E>=32`, `2×` local em `cayley_mos_grouped.cu`) |
| `scar_dev_accum_or_atomic_add_capped_f64_to_f32` | `native/src/cuda/cayley_mos_grouped.cu` | `native/src/cuda/scar_cuda_common.cuh` (acumulador aditivo NaN-safe com teto `±cap` e `+=` sem atômico em `single_cta`, `8×` local em `cayley_mos_grouped.cu`) |
| `ScarMosPhaseASmem` | `native/src/cuda/cayley_mos_grouped.cu` | `native/src/cuda/scar_cuda_common.cuh` (arena SRAM `+0 B` dentro de `u_sm` para hoisting `-R_mix(pole_e)` na Fase A MoS, `1×` local) |
| `ScarMosB34OneSmem` | `native/src/cuda/cayley_mos_grouped.cu` | `native/src/cuda/scar_cuda_common.cuh` (arena SRAM `+0 B` dentro de `u_sm` para fusão B3+B4 em leitura única MoS, `1×` local) |
| `scar_dev_mos_stage_one_tile_128` | `native/src/cuda/cayley_mos_grouped.cu` | `native/src/cuda/scar_cuda_common.cuh` (staging 64-col de matriz única `U`/`B` MoS, `3×` local em `cayley_mos_grouped.cu`) |
| `scar_dev_mos_b34_fused_one_128` | `native/src/cuda/cayley_mos_grouped.cu` | `native/src/cuda/scar_cuda_common.cuh` (núcleo fundido B3+B4 em leitura única por lado U/B com fallback fail-closed, `2×` local em `cayley_mos_grouped.cu`) |
| `scar_dev_mos_b34_unfused_fp64_one_128` | `native/src/cuda/cayley_mos_grouped.cu` | `native/src/cuda/scar_cuda_common.cuh` (fallback exato FP64 independente por lado U/B para extremos/dimensões largas, `2×` local em `cayley_mos_grouped.cu`) |
| `scar_dev_prefetch_e8_vernier_raw` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (prefetch não-bloqueante `LDG.32`/`LDG.64` de Vernier 4/8-bit, `8×` local em `e8_substrate.cu`) |
| `scar_dev_hadd_e8_pair_u32` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (`HFMA2` 0.0-ULP exato E8+Vernier em pares FP16, `8×` local em `e8_substrate.cu`) |
| `scar_dev_hmul_e8_pair_u32` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (`HMUL2` 0.0-ULP exato de casca `E8-MultiShell` em pares FP16, `4×` local em `e8_substrate.cu`) |
| `scar_dev_decode_e8_vernier_cw_h16` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (decodificador 100% 32-bank SMEM `s_e8_h16` + `HMUL2` MultiShell + `HFMA2` sem `__constant__`, `2×` local em `e8_substrate.cu`) |
| `scar_dev_load_sanitized_f32` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (load vetorizado templated `<N, CheckBounds, Sanitize>` `float4`/escalar em `e8_substrate.cu`, `6×` local) |
| `scar_dev_store_b64x32_fwd_h16` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (decodificador `<TileN>` 1-codeword/thread `STS.128` para `b_hi[64|128][40]` row-major, `8×` local em `e8_substrate.cu`) |
| `scar_dev_store_b64x32_bwd_h16` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (decodificador 1-codeword/thread transposto `0`-bank-conflict para `b_hi[64][40]`, `4×` local em `e8_substrate.cu`) |
| `scar_dev_scale_reg8_2step` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (reescala pós-prefetch 2-passos `2^E` em 8 registradores, `2×` local em `e8_substrate.cu`) |
| `SCAR_E8_PREPACK_RANGE_MAX` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (teto unificado de faixa dinâmica `2^22 = 4194304.0` para pré-empacotamento `fwd_prep` e `bwd_prep`, `rel_err <= 2^-14 < 1e-4`, `3×` em `e8_substrate.cu`) |
| `scar_e8_any_ext_ptr` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (ponteiro alinhado `uint32_t*` `d_any_ext` dentro de `xa_scratch` quando `N >= 2`, `2×` em `e8_substrate.cu`) |
| `scar_dev_e8_reduce4_max_min_nz` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (redutor escalar Lei-6-puro 4-vias `(max, min_nz, any_nz)`, `2×` em `e8_substrate.cu`) |
| `scar_dev_e8_classify_row_2e_policy` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (classificador único `prepack` vs `ext` + escala `2^E` + `atomicOr(d_any_ext)`, `2×` em `e8_substrate.cu`) |
| `scar_dev_load_prepack_octad_u4` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (load `2× LDG.128` de octade `(hi8, lo8)` em `x_rot_buf`, `3×` em `e8_substrate.cu`) |
| `scar_dev_unpack_prepack_octad_elem_f32` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (unpack escalar de octade `(hi8, lo8)` em `scar_lowrank_proj_fwd_kernel`, `2×` local em `e8_substrate.cu`) |
| `scar_dev_load_xrot_8_f32` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (load transparente `8× f32`, unpack 1-slice FP16 ou octad 2-slice em tiles mistos `e8_fwd_ext`, `2×` local em `e8_substrate.cu`) |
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
| `scar_cuda_szr6_store_scalar` | `native/src/cuda/scar_scientific_cuda.cu` | `native/src/cuda/scar_cuda_common.cuh` (gravador escalar unificado por largura `{1,2,4,8}` + `scar_core_maybe_bswap*` em `SZR6 v2` unpack & patch CUDA, `5×` local) |
| `cuda_popcnt_lookup` | `native/src/cuda/scar_scientific_cuda.cu` | `native/src/cuda/scar_cuda_common.cuh` (consulta O(1) de máscara POPCNT 64-bit delegando a `scar_core_popcnt_dir_slot_u64`, `4×` local em `scar_scientific_cuda.cu`) |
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
| `scar_dev_block64_cholesky_inv_smem256` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (núcleo Block-64 Cholesky inverso `.shared` puro Lei 6, `2×` local em `e8_substrate.cu`) |
| `scar_cuda_eval_flow_generators_and_mos_chunk` | `native/src/cuda/uvv_titan_engine.cu` | `native/src/cuda/scar_cuda_common.cuh` (avaliador por pulse-chunk de geradores `FLOW + MoS`, compartilhado por fwd & bwd) |
| `scar_cuda_run_flow_halfstep_fwd` | `native/src/cuda/uvv_titan_engine.cu` | `native/src/cuda/scar_cuda_common.cuh` (se outro motor CUDA orquestrar macro-ciclos) |
| `scar_cuda_run_flow_halfstep_bwd` | `native/src/cuda/uvv_titan_engine.cu` | `native/src/cuda/scar_cuda_common.cuh` (se outro motor CUDA orquestrar macro-ciclos) |
| `scar_cuda_run_mixer_fwd` | `native/src/cuda/uvv_titan_engine.cu` | `native/src/cuda/scar_cuda_common.cuh` (se outro motor CUDA orquestrar macro-ciclos) |
| `scar_cuda_run_mixer_bwd` | `native/src/cuda/uvv_titan_engine.cu` | `native/src/cuda/scar_cuda_common.cuh` (se outro motor CUDA orquestrar macro-ciclos) |
| `scar_chunk_active_count_kernel` | `native/src/cuda/uvv_titan_engine.cu` | `native/src/cuda/scar_cuda_common.cuh` (kernel 1T Zero-Sync de contagem ativa por pulse-chunk, `4×` local) |
| `scar_accum_ecnt_sat_kernel` | `native/src/cuda/uvv_titan_engine.cu` | `native/src/cuda/scar_cuda_common.cuh` (acumulador saturante `int64->int32` de hits por especialista `MoS` entre pulse-chunks, `1×` local) |
| `scar_cuda_compute_seq_arena_dims` | `native/src/cuda/uvv_titan_engine.cu` | `native/src/cuda/scar_cuda_common.cuh` (dimensões/guardas overflow únicas compartilhadas por Fwd, Train e Estimator, `2×` local) |
| `scar_cuda_push_cycle_fwd_scratch` | `native/src/cuda/uvv_titan_engine.cu` | `native/src/cuda/scar_cuda_common.cuh` (layout único de scratch chunked dos macro-ciclos compartilhado por Fwd e Train, `2×` local) |
| `scar_cuda_bind_cycle_fwd_ws` | `native/src/cuda/uvv_titan_engine.cu` | `native/src/cuda/scar_cuda_common.cuh` (binder POD `ScarCudaCycleWorkspace` compartilhado por Fwd e Train, `2×` local) |
| `scar_cuda_compute_fwd_arena_layout` | `native/src/cuda/uvv_titan_engine.cu` | `native/src/cuda/scar_cuda_common.cuh` (layout de união disjunta do forward `M5.14a`, `1×` local) |
| `scar_cuda_compute_train_arena_layout` | `native/src/cuda/uvv_titan_engine.cu` | `native/src/cuda/scar_cuda_common.cuh` (layout de união disjunta + sub-união do treino compartilhado por `train_step_no_grad` e `estimate_train_arena_bytes`, `2×` local) |
| `scar_mos_validate_base_dims` | `native/src/cuda/cayley_mos_grouped.cu` | `native/src/cuda/scar_cuda_common.cuh` (validador único de dimensões `MoS 2-bit` compartilhado por `fwd`/`bwd_accum`/`bwd_commit`/`bwd`, `4×` local) |
| `scar_mos_compute_gq_bytes` | `native/src/cuda/cayley_mos_grouped.cu` | `native/src/cuda/scar_cuda_common.cuh` (cálculo overflow-safe de bytes de `d_mos_gq` compartilhado por `bwd_accum`/`bwd_commit`/`bwd`, `3×` local) |
| `scar_sinkhorn_update_dual_kernel` | `native/src/cuda/uvv_titan_engine.cu` | `native/src/cuda/cayley_mos_grouped.cu` (se outro pipeline CUDA usar re-basin Sinkhorn) |
| `scar_sinkhorn_extract_bijective_perm_kernel` | `native/src/cuda/uvv_titan_engine.cu` | `native/src/cuda/cayley_mos_grouped.cu` (extrator de permutação bijetiva `0 B` SMEM via `d_used_r/c` arena, `1×` local) |
| `scar_mos_gather_permuted_kernel` | `native/src/cuda/uvv_titan_engine.cu` | `native/src/cuda/scar_cuda_common.cuh` (kernel template `<typename T>` unificado de gather permutado `Sinkhorn-Perm`, `1` TU local) |
| `scar_launch_mos_permute_buf` | `native/src/cuda/uvv_titan_engine.cu` | `native/src/cuda/scar_cuda_common.cuh` (helper host `<typename T>` `gather + D2D` para os 7 buffers acoplados de `MoS`, `7×` local) |
| `scar_sinkhorn_rebasin_family` | `native/src/cuda/uvv_titan_engine.cu` | `native/src/cuda/cayley_mos_grouped.cu` (orquestrador `Sinkhorn-Perm` por banco `form`/`world`, `2×` local) |
| `scar_atls_compute_ws_layout` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (se outro `.cu` compartilhar workspace `ATLS`) |
| `scar_dev_e8_lut_score_f64` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (escore Voronoi 8D `dot - 0.5*n2` sobre `c_lut_e8`, `2×` local em `e8_substrate.cu`) |
| `scar_dev_warp0_accum_flips` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (redução warp-0 e commit atômico de `flips` `E8`, `3×` local em `e8_substrate.cu`) |
| `scar_dev_unpack_mom_elem` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (desempacotador unificado INT4/INT8 de momento `UVV`, `7×` local em `e8_substrate.cu`) |
| `scar_dev_encode_e8_smem_octad` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (wrapper Law-6 `.shared`-puro `s_wrot[64]` -> `scar_core_conway_sloane_encode_vec8`, fallback `1×` dentro de `scar_dev_encode_e8_ms_smem_octad`) |
| `scar_dev_encode_e8_ms_smem_octad` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (wrapper Law-6 `.shared`-puro `s_wrot[64]` -> `scar_core_conway_sloane_encode_vec8_ms_fast_f32`, `5×` local em `e8_substrate.cu`) |
| `scar_dev_is_exact_legacy_h8_241` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (guarda única de preservação zero-resíduo do código legado `241` em `sym_h8=1`, `2×` local em `e8_substrate.cu`) |
| `scar_dev_e8_bwd_fused_fwht_row_warp32` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (epílogo warp-32 `FWHT-64` inversa + sinais Rademacher fundido no `bwd_dxrot` fast, 1-slice e ext, `3×` local em `e8_substrate.cu`) |
| `scar_dev_e8_fwd_write_epilogue_staged_elem` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (epílogo `.shared`-puro low-rank staged compartilhado por `fwd_prepack` `64x64` e `fwd_1slice` `128x128`, `2×` local em `e8_substrate.cu`) |
| `scar_dev_e8_fwd_stage_epilogue_256t` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (stager cooperativo 256T `.shared`-puro `<TileM, TileN>` de `xa_ep`/`b_u8`/`bp_h`, `2×` local em `e8_substrate.cu`) |
| `scar_dev_uvv_prepack_classify_row` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (classificador `2^E` e contraste `1-slice`/`2-slice` compartilhado por `mat_t_kernel` e `mat_t_emit_kernel`, `2×` local em `e8_substrate.cu`) |
| `scar_dev_uvv_prepack_store_octad_u4` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (emissor `STG.128` 1-slice/2-slice compartilhado por `mat_t_kernel` e `mat_t_emit_kernel`, `2×` local em `e8_substrate.cu`) |
| `scar_dev_project_bp_delta_tile256` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (projeção fast-scar `bp_delta` 256T 8-warps com redução cooperativa pós-loop, `2×` local em `e8_substrate.cu`) |
| `scar_dev_project_and_consolidate_bp_tile256` | `native/src/cuda/e8_substrate.cu` | `native/src/cuda/scar_cuda_common.cuh` (projeção fast-scar `ap_f16` via `FWHT-64` warp-32 + consolidação `65%` de `bp_delta` 256T, `2×` local em `e8_substrate.cu`) |
| `scar_mh_head_unit_norm_qk_kernel` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (normalização `unit_2e` 1-warp/cabeça Stage-0 MH, `1×` local em `scache_uscar_rrr.cu`) |
| `scar_mh_head_unit_norm_qk_bwd_inplace_kernel` | `native/src/cuda/scache_uscar_rrr.cu` | `native/src/cuda/scar_cuda_common.cuh` (pullback in-place `unit_2e` por cabeça entre `cuda_wy_bwd_scan` e Ring/Biorth, `1×` local em `scache_uscar_rrr.cu`) |
| `scar_cuda_run_inner_mem_stage_fwd` | `native/src/cuda/uvv_titan_engine.cu` | `native/src/cuda/scar_cuda_common.cuh` (estágio interno `Pure-MH-WY` forward compartilhado por `forward_chunk` e `train_step_no_grad`, `2×` local em `uvv_titan_engine.cu`) |
| `scar_cuda_run_inner_mem_stage_bwd` | `native/src/cuda/uvv_titan_engine.cu` | `native/src/cuda/scar_cuda_common.cuh` (estágio interno `Pure-MH-WY` reverso $\mathcal{O}(1)$ + UVV no Estágio 7, `1×` local em `uvv_titan_engine.cu`) |
| `scar_wake_dormant_mh_stage0_heads_kernel` | `native/src/cuda/uvv_titan_engine.cu` | `native/src/cuda/scar_cuda_common.cuh` (wake Zero-Sync Passo-1 de cabeças MH Camada-0 recém-expandidas `Q_h==K_h` harmônico E8, `1×` local em `uvv_titan_engine.cu`) |
| `scar_wake_dormant_mh_stage0_heads` | `native/src/cuda/uvv_titan_engine.cu` | `native/src/cuda/scar_cuda_common.cuh` (orquestrador Zero-Sync Passo-1 acoplado a `scar_wake_dormant_collinear_mos`, `1×` local em `uvv_titan_engine.cu`) |

### Estado 3 — Dívida DRY Aberta
- **0 itens.**
