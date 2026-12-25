# Categoria E2 — Structs ABI GPU (`scar_gpu_abi_structs.inc`) & Motores/Kernels `CUDA` (`src/cuda/*.cu`)

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `E2`** · **`89` Estado 1 + `37` Estado 2 = `126` símbolos (`0` Estado 3)**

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
| `ScarGpuQw4SampleParams` | `native/include/scar_gpu_abi_structs.inc` | C11 / C++20 / CUDA / MSL | ABI `48B` amostragem `Tsallis-1.5` + `m_8` auto-temp + reativo + `0xFFFFFFFFu` vácuo + `Noble-8 QMC` (`scar_qw4_internal.h` + `scar_infer_shaders.metal` + `scar_qw4_metal.mm` + `scar_qw4_cuda.cu`, Wave 2D-3) |
| `ScarGpuMoeExpertSlot` | `native/include/scar_gpu_abi_structs.inc` | C11 / C++20 / CUDA / MSL | ABI `80B` slot pré-indexado de especialista (`pool_idx` multi-pool `0..3`) em `LayerMoESlab` para despacho GPU-only Zero-Sync (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `ScarGpuQw4ScacheParams` | `native/include/scar_gpu_abi_structs.inc` | C11 / C++20 / CUDA / MSL | ABI `96B` passo `SCache MH` $\mathcal{O}(1)$ (`W_fast` + `ScarRingBank` + `Pinned Sinks` + `BiorthDualWheel` LOO + fase `SO(2)` + `bank_cfg`, `scar_infer_shaders.metal` + `scar_qw4_metal.mm` + `scar_qw4_cuda.cu`, Wave 2D-0) |
| `ScarGpuQw4ElemParams` | `native/include/scar_gpu_abi_structs.inc` | C11 / C++20 / CUDA / MSL | ABI `32B` unificada para `2^E` RMS, porta $C^1$, residual, acumulação MoE, SCache e `CALIB_ACCUM` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm` + `scar_qw4_cuda.cu`, Wave 2J-4) |
| `ScarGpuMoeGemmChunk` | `native/include/scar_gpu_abi_structs.inc` | C11 / C++20 / CUDA / MSL | ABI `16B` descritor de micro-chunk MoE (`slot_idx`, `start_assign`, `t_cnt`, `flags`) emitido por `k_qw4_moe_group_sort` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `ScarGpuMoeGroupSortParams` | `native/include/scar_gpu_abi_structs.inc` | C11 / C++20 / CUDA / MSL | ABI `48B` parâmetros de agrupamento bitônico GPU-side + geração de `ScarGpuIndirectArgs[7]` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm` + `scar_qw4_cuda.cu`) |
| `SCAR_QW4_ELEM_MODE_RMS_2E` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Modo `0u` de `k_qw4_elem_op` (`2^E` RMS, `MSL` + `CUDA`, Step 2B) |
| `SCAR_QW4_ELEM_MODE_C1_GATE_MUL` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Modo `1u` de `k_qw4_elem_op` (porta $C^1$ MoE, `MSL` + `CUDA`, Step 2B) |
| `SCAR_QW4_ELEM_MODE_RES_ADD` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Modo `2u` de `k_qw4_elem_op` (soma residual HC, `MSL` + `CUDA`, Step 2B) |
| `SCAR_QW4_ELEM_MODE_MOE_ACCUM` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Modo `3u` de `k_qw4_elem_op` (acumulação Top-K + shared, `MSL` + `CUDA`, Step 2B) |
| `SCAR_QW4_ELEM_MODE_HC_COLLAPSE` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Modo `4u` de `k_qw4_elem_op` (colapso médio HC, `MSL` + `CUDA`, Step 2B) |
| `SCAR_QW4_ELEM_MODE_SCACHE_FINISH` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Modo `5u` de `k_qw4_elem_op` (injeção `.uscar` + porta Q, `MSL` + `CUDA`, Step 2B) |
| `SCAR_QW4_ELEM_MODE_HC_CONTRACT` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Modo `6u` de `k_qw4_elem_op` (contração $2^E$ HC, `MSL` + `CUDA`, Step 2B) |
| `SCAR_QW4_ELEM_MODE_QSA_DEINTERLEAVE` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Modo `7u` de `k_qw4_elem_op` (deinterleave Q+gate, `MSL` + `CUDA`, Step 2B) |
| `SCAR_QW4_ELEM_MODE_USCAR_CAP_OBS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Modo `8u` de `k_qw4_elem_op` (captura Online RRR, `MSL` + `CUDA`, Step 2B) |
| `SCAR_QW4_ELEM_MODE_DN_PREP_QK` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Modo `9u` de `k_qw4_elem_op` (normalização `SatL2` Q/K + `rsqrt(kd)` DeltaNet hoisted, `Metal` + `MSL`, Wave 2G-1) |
| `SCAR_QW4_ELEM_MODE_SCACHE_PREP_Q_SO2` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Modo `10u` de `k_qw4_elem_op` (empacotamento + rotação `SO(2)` de `Q` em `d_work_d` preservando `q_raw`, `Metal` + `MSL`, Wave 2H-1) |
| `scar_core_qw4_pack_rms_aux0` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Empacotador retrocompatível `(has_w, skip_rms, apply_z_gate, row_stride)` em `ep.aux0` (`Metal` + Gate 27z, Wave 2G-1) |
| `scar_core_qw4_rms_aux0_has_w` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Extrator `has_w` de `ep.aux0` (`MSL` + `CUDA`, Wave 2G-1) |
| `scar_core_qw4_rms_aux0_skip_rms` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Extrator `skip_rms` de `ep.aux0` (`MSL` + `CUDA`, Wave 2G-1) |
| `scar_core_qw4_rms_aux0_apply_z_gate` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Extrator `apply_z_gate` de `ep.aux0` (`MSL` + `CUDA`, Wave 2G-1) |
| `scar_core_qw4_rms_aux0_row_stride` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Extrator `row_stride` explícito por token de `ep.aux0` (`MSL` + `CUDA`, Wave 2G-1) |
| `SCAR_QW4_ENGRAM_FLAG_HAS_CONV` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Bit `0x01u` de `ScarGpuEngramFuseParams.flags` (`Metal` + `MSL` + `CUDA`, Step 2B) |
| `SCAR_QW4_ENGRAM_FLAG_HAS_NORM_KEY` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Bit `0x02u` de `ScarGpuEngramFuseParams.flags` (`Metal` + `MSL` + `CUDA`, Step 2B) |
| `SCAR_QW4_ENGRAM_FLAG_HAS_NORM_QUERY` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Bit `0x04u` de `ScarGpuEngramFuseParams.flags` (`Metal` + `MSL` + `CUDA`, Step 2B) |
| `SCAR_QW4_ENGRAM_FLAG_HAS_NORM_CONV` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Bit `0x08u` de `ScarGpuEngramFuseParams.flags` (`Metal` + `MSL` + `CUDA`, Step 2B) |
| `SCAR_QW4_ENGRAM_FLAG_BATCH_CONV_ONLY` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Bit `0x10u` de `ScarGpuEngramFuseParams.flags` para Fase 2 causal stackless em lote `k_qw4_engram_fuse` (`Metal` + `MSL` + Gate 27aa, Wave 2H-1) |
| `scar_qw4_validate_and_build_routed_slot` | `native/include/scar_qw4_internal.h` | C11 / C++20 / CUDA | Validador Law-1 e construtor único de `ScarGpuMoeExpertSlot` (`Metal` + `CUDA`, Step 2B) |
| `ScarQw4CudaEngine` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Handle opaco do motor NVIDIA CUDA residente em HBM (Step 2B) |
| `ScarQw4CudaStats` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Telemetria de dispositivo/VRAM do motor CUDA (Step 2B) |
| `scar_qw4_backend_init_cuda` | `native/include/scar_qw4_agent.h` | C11 / C++20 / CUDA | Inicializador de vtable `ScarQw4BackendOps` para `ScarQw4CudaEngine` (Step 2B) |
| `scar_qw4_cuda_is_available` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Sondagem de dispositivo NVIDIA CUDA ativo (Step 2B) |
| `scar_qw4_cuda_block_gemv_f32` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Block-GEMV `SC2DSCAR v2` standalone em CUDA (Step 2B) |
| `scar_qw4_cuda_open` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Abertura fail-closed + upload HBM em chunks 64 MiB (Step 2B) |
| `scar_qw4_cuda_close` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Liberação completa de buffers CUDA, pinned host & mmaps (Step 2B) |
| `scar_qw4_cuda_reset_state` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Reset O(1) de estado recorrente CUDA (Step 2B) |
| `scar_qw4_cuda_clear_recent_tokens` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Limpeza exclusiva do anel anti-loop em CUDA (Step 2B) |
| `scar_qw4_cuda_get_info` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Consulta `ScarQw4ModelInfo` do motor CUDA (Step 2B) |
| `scar_qw4_cuda_state_bytes` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Bytes persistentes O(1) do motor CUDA (Step 2B) |
| `scar_qw4_cuda_get_stats` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Consulta `ScarQw4CudaStats` (Step 2B) |
| `scar_qw4_cuda_get_bpe` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | View `SCARBPE1` associada ao motor CUDA (Step 2B) |
| `scar_qw4_cuda_step_token_ex` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Passo single-token Zero-Sync com flags em CUDA (Step 2B) |
| `scar_qw4_cuda_step_token` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Passo single-token padrão em CUDA (Step 2B) |
| `scar_qw4_cuda_prefill_tokens` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Prefill em lotes `B <= 128` Zero-Sync em CUDA (Step 2B) |
| `scar_qw4_cuda_gdpr_wipe_0x00` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Apagamento cirúrgico `< 1 ms` GDPR `0x00` host+VRAM (Step 2B) |
| `scar_qw4_cuda_uscar_remember_tokens` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Cunhagem Online RRR `.uscar v2` + sync HBM em CUDA (Step 2B) |
| `scar_qw4_cuda_uscar_drain_biorth` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Drain Biorth -> `.uscar v2` + sync HBM em CUDA (Step 2B) |
| `scar_qw4_cuda_uscar_get_stats` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Estatísticas `.uscar v2` no motor CUDA (Step 2B) |
| `scar_qw4_cuda_set_readout_params` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Ajuste dinâmico de `inv_temp`/`vacuum_kappa`/`anti_loop_pen` CUDA (Step 2B) |
| `scar_qw4_cuda_state_geom_hash` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Hash geométrico cross-backend `SCARQW4S v1/v2` em CUDA (Step 2B / Wave 2D-0) |
| `scar_qw4_cuda_uscar_fingerprint` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Fingerprint `.uscar v2` em CUDA (Step 2B) |
| `scar_qw4_cuda_state_snapshot_bytes` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Tamanho exato de snapshot `SCARQW4S v1/v2` em CUDA (Step 2B / Wave 2D-0) |
| `scar_qw4_cuda_save_state_mem` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Snapshot binário `SCARQW4S v1/v2` em RAM via D2H staging (Step 2B / Wave 2D-0) |
| `scar_qw4_cuda_load_state_mem` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Restauração transacional `SCARQW4S v1/v2` em RAM via H2D staging (Step 2B / Wave 2D-0) |
| `scar_qw4_cuda_save_state_file` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Snapshot binário atômico `SCARQW4S v1/v2` em disco em CUDA (Step 2B / Wave 2D-0) |
| `scar_qw4_cuda_load_state_file` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Restauração transacional `SCARQW4S v1/v2` de disco em CUDA (Step 2B / Wave 2D-0) |
| `scar_qw4_cuda_spec_verify_tokens` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Verificação especulativa sequencial early-exit em CUDA delegando a `scar_qw4_spec_verify_seq_cb` (Wave 2J-3) |
| `scar_qw4_cuda_collect_calib_stats` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Coletor empírico `SCARQW4C` Zero-Sync `2^E` em CUDA (`scar_qw4_cuda.cu` + `scar_qw4_agent.h`, Wave 2J-4) |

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
| `qw4_cu_atomic_sat_add_q15` | `native/src/cuda/scar_qw4_cuda.cu` | `native/src/cuda/scar_cuda_common.cuh` (CAS lock-free saturado Q15 `<= 1u << 30`, `2×` local em `k_qw4_scache_mh_recall`, Wave 2D-0) |
| `qw4_cu_map_ring_slot` | `native/src/cuda/scar_qw4_cuda.cu` | `native/src/cuda/scar_cuda_common.cuh` (mapeador `.shared` puro índice lógico -> slot global `ScarRingBank`, `3×` local em `k_qw4_scache_mh_recall`, Wave 2D-0) |
| `qw4_cu_map_biorth_slot_pref` | `native/src/cuda/scar_qw4_cuda.cu` | `native/src/cuda/scar_cuda_common.cuh` (wrapper `.shared` puro delegando a `scar_core_qw4_map_biorth_slot_pref`, `3×` local em `k_qw4_scache_mh_recall`, Wave 2H-2) |
| `qw4_cu_top8_margin_256` | `native/src/cuda/scar_qw4_cuda.cu` | `native/src/cuda/scar_cuda_common.cuh` (delegador 14-linhas para `scar_dev_top8_insert_f32` + `scar_dev_coop256_extract_top8_f64` em `k_qw4_tsallis15_stage3`, `3×` local, Wave 2D-3) |
| `k_qw4_scache_bank_clear` | `native/src/cuda/scar_qw4_cuda.cu` | Já em `scar_qw4_cuda.cu` (kernel O(1) zero-barrier de limpeza seletiva `bank_mask` em VRAM CUDA, Wave 2D-0/2D-2) |
| `k_qw4_scache_bank_compact_tag` | `native/src/cuda/scar_qw4_cuda.cu` | Já em `scar_qw4_cuda.cu` (kernel Zero-Sync 3-reversões de compactação `SUPERSEDE` por `ring_tag`, 4 B `.shared`, Wave 2D-2) |
| `qw4_cu_ring_load_f32` | `native/src/cuda/scar_qw4_cuda.cu` | `native/src/cuda/scar_cuda_common.cuh` (leitor unificado FP32/FP16 `2^E` de `ring_k`/`ring_v`, local em `scar_qw4_cuda.cu`, Wave 2D-2) |
| `qw4_cu_zero_ring_slots` | `native/src/cuda/scar_qw4_cuda.cu` | `native/src/cuda/scar_cuda_common.cuh` (zerador cooperativo 256T FP32/FP16 + `n_aux_rows` compartilhado por `bank_clear` e `bank_compact_tag`, `3×` local em `scar_qw4_cuda.cu`, Wave 2D-2) |
| `qw4_cu_upload_bank_specs_async` | `native/src/cuda/scar_qw4_cuda.cu` | Já em `scar_qw4_cuda.cu` (upload assíncrono único `cfg.ring_banks -> d_sc_meta_buf` em `open` + `reset_state`, Wave 2D-0) |
| `qw4_cu_hier_invalidate_bank_dev` | `native/src/cuda/scar_qw4_cuda.cu` | `native/src/cuda/scar_cuda_common.cuh` (invalidador cooperativo 256T de bolas `MasterCtrlRing` compartilhado por `bank_clear` e `bank_compact_tag`, 1-TU local em `scar_qw4_cuda.cu`, Wave 2D-4) |
| `qw4_cu_ring_slot_score_warp` | `native/src/cuda/scar_qw4_cuda.cu` | `native/src/cuda/scar_cuda_common.cuh` (score warp 2^E FP32/FP16 em `.shared` puro compartilhado por Stage 1 & Stage 2 de `k_qw4_scache_mh_recall`, 1-TU local em `scar_qw4_cuda.cu`, Wave 2D-4) |
| `SCAR_QW4_RMS_AUX0_HAS_W_BIT` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (bit `0x01u` `has_w` em `ep.aux0`, Wave 2G-1) |
| `SCAR_QW4_RMS_AUX0_SKIP_RMS_BIT` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (bit `0x02u` `skip_rms` em `ep.aux0`, Wave 2G-1) |
| `SCAR_QW4_RMS_AUX0_Z_GATE_BIT` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (bit `0x04u` `apply_z_gate` em `ep.aux0`, Wave 2G-1) |
| `SCAR_QW4_RMS_AUX0_STRIDE_SHIFT` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (shift `3u` de `row_stride` em `ep.aux0`, Wave 2G-1) |
| `qw4_cu_alloc_zero` | `native/src/cuda/scar_qw4_cuda.cu` | `native/src/cuda/scar_cuda_common.cuh` (alocador assíncrono `cudaMalloc` + `cudaMemsetAsync` com rollback fail-closed, `28×` local em `scar_qw4_cuda.cu`, Wave 2J-4 R4) |
| `qw4_cu_launch_moe_route` | `native/src/cuda/scar_qw4_cuda.cu` | `native/src/cuda/scar_cuda_common.cuh` (lançador único `moe_gate` GEMM/GEMV + `k_qw4_moe_route_tsallis15` + `CALIB_ACCUM` compartilhado por `step_token_ex` e `prefill_chunk_async`, `2×` local em `scar_qw4_cuda.cu`, Wave 2J-4 R2) |

### Estado 3 — Dívida DRY Aberta
- **0 itens.**
