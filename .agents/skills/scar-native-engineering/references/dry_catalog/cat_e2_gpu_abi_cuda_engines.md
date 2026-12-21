# Categoria E2 — Structs ABI GPU (`scar_gpu_abi_structs.inc`) & Motores/Kernels `CUDA` (`src/cuda/*.cu`)

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `E2`** · **`37` Estado 1 + `20` Estado 2 = `57` símbolos (`0` Estado 3)**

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
| `ScarGpuMoeExpertSlot` | `native/include/scar_gpu_abi_structs.inc` | C11 / C++20 / CUDA / MSL | ABI `80B` slot pré-indexado de especialista (`pool_idx` multi-pool `0..3`) em `LayerMoESlab` para despacho GPU-only Zero-Sync (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `ScarGpuQw4ScacheParams` | `native/include/scar_gpu_abi_structs.inc` | C11 / C++20 / CUDA / MSL | ABI `80B` passo `SCache MH` $\mathcal{O}(1)$ transplantado (`W_fast` + `SlidingRing` + `Pinned Sinks` + `BiorthDualWheel` LOO + fase `SO(2)` + `ring_beta`, `scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `ScarGpuQw4ElemParams` | `native/include/scar_gpu_abi_structs.inc` | C11 / C++20 / CUDA / MSL | ABI `32B` unificada para `2^E` RMS, porta $C^1$, residual, acumulação MoE e acabamento SCache (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `ScarGpuMoeGemmChunk` | `native/include/scar_gpu_abi_structs.inc` | C11 / C++20 / CUDA / MSL | ABI `16B` descritor de micro-chunk MoE (`slot_idx`, `start_assign`, `t_cnt`, `flags`) emitido por `k_qw4_moe_group_sort` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `ScarGpuMoeGroupSortParams` | `native/include/scar_gpu_abi_structs.inc` | C11 / C++20 / CUDA / MSL | ABI `48B` parâmetros de agrupamento bitônico GPU-side + geração de `ScarGpuIndirectArgs[7]` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |

### Estado 2 — Uso Único (`<= 1` uso direto ou `1` TU local, Alvo de Promoção Definido)
| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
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

### Estado 3 — Dívida DRY Aberta
- **0 itens.**
