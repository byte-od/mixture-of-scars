# Categoria E2 — `scar_gpu_abi_structs.inc`, ABI de Kernels GPU & Motores `CUDA`

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `E2`** · **`89` Estado 1 + `4` Estado 2 = `93` símbolos (`0` Estado 3)**

## Categoria E2 — `scar_gpu_abi_structs.inc`, ABI de Kernels GPU & Motores `CUDA`

### Estado 1 — Canônico Compartilhado (Reuso Obrigatório, Zero Bypass)
| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `ScarGpuIndirectArgs` | `native/include/scar_gpu_abi_structs.inc` | All | Despacho indireto GPU (`12B`, `static_assert`) |
| `ScarGpuFrontendParams` | `native/include/scar_gpu_abi_structs.inc` | All | ABI Frontend + `F2 CSR` (`48B`) |
| `ScarGpuGemmParams` | `native/include/scar_gpu_abi_structs.inc` | All | ABI GEMM `E8+Ternário` (`32B`) |
| `ScarGpuGemmPreMeta` | `native/include/scar_gpu_abi_structs.inc` | All | ABI metadados por linha do pré-estágio 1-TG GEMM `2^E` (`16B`, `static_assert`) |
| `ScarGpuBusParams` | `native/include/scar_gpu_abi_structs.inc` | All | ABI `SCache` + `WY` + `Biorth` (`96B`) |
| `ScarGpuFlowPrepParams` | `native/include/scar_gpu_abi_structs.inc` | All | ABI preparação de condicionamento de fluxo (`32B`) |
| `ScarGpuCayleyMosParams` | `native/include/scar_gpu_abi_structs.inc` | All | ABI `Cayley–Woodbury + MoS` (`48B`) |
| `ScarGpuMixerParams` | `native/include/scar_gpu_abi_structs.inc` | All | ABI `BlockCayley` harmonic mixer (`16B`) |
| `ScarGpuHeadParams` | `native/include/scar_gpu_abi_structs.inc` | All | ABI `SphericalCapSimplexHead` (`32B`) |
| `ScarGpuPoint3DParams` | `native/include/scar_gpu_abi_structs.inc` | All | ABI `PointScarFlow 3D` (`32B`) |
| `ScarGpuUscarQueryParams` | `native/include/scar_gpu_abi_structs.inc` | All | ABI consulta $\mathcal{O}(1)$ `.uscar v2` (`32B`) |
| `ScarGpuGjCayleyParams` | `native/include/scar_gpu_abi_structs.inc` | All | ABI `Cayley` no `Ghost-Jump` (`32B`) |
| `ScarGpuGhostJumpParams` | `native/include/scar_gpu_abi_structs.inc` | All | ABI `VirtualGhostJumpDelta` (`128B`, inclui `enable_scache_mh`) |
| `ScarGpuUScarBucketDir` | `native/include/scar_gpu_abi_structs.inc` | All | Diretório único de bucket `.uscar v2` (`64B`, typedef `UScarBucketDirEntry`) |
| `ScarGpuUScarMeta` | `native/include/scar_gpu_abi_structs.inc` | All | Metadado único de cartucho `.uscar v2` (`64B`, typedef `UScarCartridgeMeta`) |
| `ScarGpuSci2DGatherParams` | `native/include/scar_gpu_abi_structs.inc` | All | ABI gather $\mathcal{O}(1)$ `SC2DSCAR v2` (`96B`) |
| `ScarGpuSci2DQuantParams` | `native/include/scar_gpu_abi_structs.inc` | All | ABI batch Block-64 quantize `SC2DSCAR v2` (`32B`) |
| `ScarGpuSci2DEncPrepParams` | `native/include/scar_gpu_abi_structs.inc` | All | ABI preparação/Ruiz/pad64 de encode `SC2DSCAR v2` (`32B`) |
| `ScarGpuSci2DEncRecParams` | `native/include/scar_gpu_abi_structs.inc` | All | ABI reconstrução `rec_bits` para spikes CSR de encode `SC2DSCAR v2` (`32B`) |
| `ScarGpuNdGramParams` | `native/include/scar_gpu_abi_structs.inc` | All | ABI Gram espectral 3D `SCARNDv1` (`32B`) |
| `ScarGpuNdSynthParams` | `native/include/scar_gpu_abi_structs.inc` | All | ABI síntese 3D Tucker, `NAN_FIBER`, `POPCNT_NANMASK` & spikes3d `SCARNDv1` (`48B`) |
| `ScarGpuNdProjParams` | `native/include/scar_gpu_abi_structs.inc` | All | ABI projeção espectral Tucker 3D `SCARNDv1` (`16B`) |
| `ScarGpuNd3DSpike` | `native/include/scar_gpu_abi_structs.inc` | All | Registro único de spike 3D (`8B`, `flat_idx` + `exact_bits`) em `SCARNDv1` |
| `ScarGpuZarrPatchEntryU64` | `native/include/scar_gpu_abi_structs.inc` | All | Registro único de patch exato 64-bit (`16B`, typedef `ScarZarrPatchEntryU64`) em `SZR6 v2` |
| `ScarZarrPatchEntryU64` | `native/include/scar_scientific_codec.h` | C/C++/CUDA | Typedef canônico para `ScarGpuZarrPatchEntryU64` (`16B`, zero struct privada em C99) |
| `ScarGpuSzr6UnpackParams` | `native/include/scar_gpu_abi_structs.inc` | All | ABI unpack 14-dtype & patches `SZR6 v2` (`32B`) |
| `ScarGpuObliqueProjParams` | `native/include/scar_gpu_abi_structs.inc` | All | ABI projetor oblíquo `Behrens–Scharf` em GPU (`16B`) |
| `ScarGpuBlockGemvParams` | `native/include/scar_gpu_abi_structs.inc` | All | ABI `64B` Block-GEMV estendido `SC2DSCAR v2` |
| `ScarGpuMoeRouteParams` | `native/include/scar_gpu_abi_structs.inc` | All | ABI `32B` roteamento MoE Top-K `<= 8` `Tsallis-1.5` |
| `ScarGpuDeltaNetStepParams` | `native/include/scar_gpu_abi_structs.inc` | All | ABI `48B` passo recorrente `Gated DeltaNet` $\mathcal{O}(1)$ zero-`eps` |
| `ScarGpuEngramFuseParams` | `native/include/scar_gpu_abi_structs.inc` | All | ABI `32B` fusão Layer-1 PLE/Engram `SCARENG1` |
| `ScarGpuQw4SampleParams` | `native/include/scar_gpu_abi_structs.inc` | All | ABI `48B` amostragem `Tsallis-1.5` + `m_8` auto-temp + reativo + `0xFFFFFFFFu` vácuo + `Noble-8 QMC` |
| `ScarGpuMoeExpertSlot` | `native/include/scar_gpu_abi_structs.inc` | All | ABI `80B` slot pré-indexado de especialista (`pool_idx` multi-pool `0..3`) em `LayerMoESlab` para despacho GPU-only Zero-Sync |
| `ScarGpuQw4ScacheParams` | `native/include/scar_gpu_abi_structs.inc` | All | ABI `96B` passo `SCache MH` $\mathcal{O}(1)$ (`W_fast` + `ScarRingBank` + `Pinned Sinks` + `BiorthDualWheel` LOO + fase `SO(2)` + `bank_cfg`) |
| `ScarGpuQw4ElemParams` | `native/include/scar_gpu_abi_structs.inc` | All | ABI `32B` unificada para `2^E` RMS, porta $C^1$, residual, acumulação MoE, SCache, `CALIB_ACCUM`, `MOE_WARM_COUNT` e `RAW_ACT` |
| `ScarGpuMoeGemmChunk` | `native/include/scar_gpu_abi_structs.inc` | All | ABI `16B` descritor de micro-chunk MoE (`slot_idx`, `start_assign`, `t_cnt`, `flags`) emitido por `k_qw4_moe_group_sort` |
| `ScarGpuMoeGroupSortParams` | `native/include/scar_gpu_abi_structs.inc` | All | ABI `48B` parâmetros de agrupamento bitônico GPU-side + geração de `ScarGpuIndirectArgs[7]` |
| `SCAR_QW4_ELEM_MODE_RMS_2E` | `native/include/scar_math_2e_core.inc` | All | Modo `0u` de `k_qw4_elem_op` (`2^E` RMS) |
| `SCAR_QW4_ELEM_MODE_C1_GATE_MUL` | `native/include/scar_math_2e_core.inc` | All | Modo `1u` de `k_qw4_elem_op` (porta $C^1$ MoE) |
| `SCAR_QW4_ELEM_MODE_RES_ADD` | `native/include/scar_math_2e_core.inc` | All | Modo `2u` de `k_qw4_elem_op` (soma residual HC) |
| `SCAR_QW4_ELEM_MODE_MOE_ACCUM` | `native/include/scar_math_2e_core.inc` | All | Modo `3u` de `k_qw4_elem_op` (acumulação Top-K + shared) |
| `SCAR_QW4_ELEM_MODE_HC_COLLAPSE` | `native/include/scar_math_2e_core.inc` | All | Modo `4u` de `k_qw4_elem_op` (colapso médio HC) |
| `SCAR_QW4_ELEM_MODE_SCACHE_FINISH` | `native/include/scar_math_2e_core.inc` | All | Modo `5u` de `k_qw4_elem_op` (injeção `.uscar` + porta Q) |
| `SCAR_QW4_ELEM_MODE_HC_CONTRACT` | `native/include/scar_math_2e_core.inc` | All | Modo `6u` de `k_qw4_elem_op` (contração $2^E$ HC) |
| `SCAR_QW4_ELEM_MODE_QSA_DEINTERLEAVE` | `native/include/scar_math_2e_core.inc` | All | Modo `7u` de `k_qw4_elem_op` (deinterleave Q+gate) |
| `SCAR_QW4_ELEM_MODE_USCAR_CAP_OBS` | `native/include/scar_math_2e_core.inc` | All | Modo `8u` de `k_qw4_elem_op` (captura Online RRR) |
| `SCAR_QW4_ELEM_MODE_DN_PREP_QK` | `native/include/scar_math_2e_core.inc` | All | Modo `9u` de `k_qw4_elem_op` (normalização `SatL2` Q/K + `rsqrt(kd)` DeltaNet hoisted) |
| `SCAR_QW4_ELEM_MODE_SCACHE_PREP_Q_SO2` | `native/include/scar_math_2e_core.inc` | All | Modo `10u` de `k_qw4_elem_op` (empacotamento + rotação `SO(2)` de `Q` em `d_work_d` preservando `q_raw`) |
| `scar_core_qw4_pack_rms_aux0` | `native/include/scar_math_2e_core.inc` | All | Empacotador retrocompatível `(has_w, skip_rms, apply_z_gate, row_stride)` em `ep.aux0` |
| `scar_core_qw4_rms_aux0_has_w` | `native/include/scar_math_2e_core.inc` | All | Extrator `has_w` de `ep.aux0` |
| `scar_core_qw4_rms_aux0_skip_rms` | `native/include/scar_math_2e_core.inc` | All | Extrator `skip_rms` de `ep.aux0` |
| `scar_core_qw4_rms_aux0_apply_z_gate` | `native/include/scar_math_2e_core.inc` | All | Extrator `apply_z_gate` de `ep.aux0` |
| `scar_core_qw4_rms_aux0_row_stride` | `native/include/scar_math_2e_core.inc` | All | Extrator `row_stride` explícito por token de `ep.aux0` |
| `SCAR_QW4_ENGRAM_FLAG_HAS_CONV` | `native/include/scar_math_2e_core.inc` | All | Bit `0x01u` de `ScarGpuEngramFuseParams.flags` |
| `SCAR_QW4_ENGRAM_FLAG_HAS_NORM_KEY` | `native/include/scar_math_2e_core.inc` | All | Bit `0x02u` de `ScarGpuEngramFuseParams.flags` |
| `SCAR_QW4_ENGRAM_FLAG_HAS_NORM_QUERY` | `native/include/scar_math_2e_core.inc` | All | Bit `0x04u` de `ScarGpuEngramFuseParams.flags` |
| `SCAR_QW4_ENGRAM_FLAG_HAS_NORM_CONV` | `native/include/scar_math_2e_core.inc` | All | Bit `0x08u` de `ScarGpuEngramFuseParams.flags` |
| `SCAR_QW4_ENGRAM_FLAG_BATCH_CONV_ONLY` | `native/include/scar_math_2e_core.inc` | All | Bit `0x10u` de `ScarGpuEngramFuseParams.flags` para Fase 2 causal stackless em lote `k_qw4_engram_fuse` |
| `scar_qw4_validate_and_build_routed_slot` | `native/include/scar_qw4_internal.h` | C/C++/CUDA | Validador Law-1 e construtor único de `ScarGpuMoeExpertSlot` |
| `ScarQw4CudaEngine` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Handle opaco do motor NVIDIA CUDA residente em HBM |
| `ScarQw4CudaStats` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Telemetria de dispositivo/VRAM do motor CUDA |
| `scar_qw4_backend_init_cuda` | `native/include/scar_qw4_agent.h` | C/C++/CUDA | Inicializador de vtable `ScarQw4BackendOps` para `ScarQw4CudaEngine` |
| `scar_qw4_cuda_is_available` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Sondagem de dispositivo NVIDIA CUDA ativo |
| `scar_qw4_cuda_block_gemv_f32` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Block-GEMV `SC2DSCAR v2` standalone em CUDA |
| `scar_qw4_cuda_open` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Abertura fail-closed + upload HBM em chunks 64 MiB |
| `scar_qw4_cuda_close` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Liberação completa de buffers CUDA, pinned host & mmaps |
| `scar_qw4_cuda_reset_state` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Reset O(1) de estado recorrente CUDA |
| `scar_qw4_cuda_clear_recent_tokens` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Limpeza exclusiva do anel anti-loop em CUDA |
| `scar_qw4_cuda_get_info` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Consulta `ScarQw4ModelInfo` do motor CUDA |
| `scar_qw4_cuda_state_bytes` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Bytes persistentes O(1) do motor CUDA |
| `scar_qw4_cuda_get_stats` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Consulta `ScarQw4CudaStats` |
| `scar_qw4_cuda_get_bpe` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | View `SCARBPE1` associada ao motor CUDA |
| `scar_qw4_cuda_step_token_ex` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Passo single-token Zero-Sync com flags em CUDA |
| `scar_qw4_cuda_step_token` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Passo single-token padrão em CUDA |
| `scar_qw4_cuda_prefill_tokens` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Prefill em lotes `B <= 128` Zero-Sync em CUDA |
| `scar_qw4_cuda_gdpr_wipe_0x00` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Apagamento cirúrgico `< 1 ms` GDPR `0x00` host+VRAM |
| `scar_qw4_cuda_uscar_remember_tokens` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Cunhagem Online RRR `.uscar v2` + sync HBM em CUDA |
| `scar_qw4_cuda_uscar_drain_biorth` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Drain Biorth -> `.uscar v2` + sync HBM em CUDA |
| `scar_qw4_cuda_uscar_get_stats` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Estatísticas `.uscar v2` no motor CUDA |
| `scar_qw4_cuda_set_readout_params` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Ajuste dinâmico de `inv_temp`/`vacuum_kappa`/`anti_loop_pen` CUDA |
| `scar_qw4_cuda_state_geom_hash` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Hash geométrico cross-backend `SCARQW4S v1/v2` em CUDA |
| `scar_qw4_cuda_uscar_fingerprint` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Fingerprint `.uscar v2` em CUDA |
| `scar_qw4_cuda_state_snapshot_bytes` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Tamanho exato de snapshot `SCARQW4S v1/v2` em CUDA |
| `scar_qw4_cuda_save_state_mem` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Snapshot binário `SCARQW4S v1/v2` em RAM via D2H staging |
| `scar_qw4_cuda_load_state_mem` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Restauração transacional `SCARQW4S v1/v2` em RAM via H2D staging |
| `scar_qw4_cuda_save_state_file` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Snapshot binário atômico `SCARQW4S v1/v2` em disco em CUDA |
| `scar_qw4_cuda_load_state_file` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Restauração transacional `SCARQW4S v1/v2` de disco em CUDA |
| `scar_qw4_cuda_spec_verify_tokens` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Verificação especulativa sequencial early-exit em CUDA delegando a `scar_qw4_spec_verify_seq_cb` |
| `scar_qw4_cuda_collect_calib_stats` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Coletor empírico `SCARQW4C` Zero-Sync `2^E` em CUDA |

### Estado 2 — Uso Único (`<= 1` uso direto ou `1` TU local, Alvo de Promoção Definido)
| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `SCAR_QW4_RMS_AUX0_HAS_W_BIT` | `native/include/scar_math_2e_core.inc` | Bit `0x01u` `has_w` em `ep.aux0` |
| `SCAR_QW4_RMS_AUX0_SKIP_RMS_BIT` | `native/include/scar_math_2e_core.inc` | Bit `0x02u` `skip_rms` em `ep.aux0` |
| `SCAR_QW4_RMS_AUX0_Z_GATE_BIT` | `native/include/scar_math_2e_core.inc` | Bit `0x04u` `apply_z_gate` em `ep.aux0` |
| `SCAR_QW4_RMS_AUX0_STRIDE_SHIFT` | `native/include/scar_math_2e_core.inc` | Shift `3u` de `row_stride` em `ep.aux0` |

### Estado 3 — Dívida DRY Aberta
- **0 itens.**
