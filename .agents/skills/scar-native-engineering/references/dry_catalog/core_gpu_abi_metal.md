# Catálogo DRY — Core — `scar_gpu_abi_structs.inc`, `scar_metal_loader.h` & `scar_metal_common.metal.inc`

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `CORE6`** · **`92` Estado 1 + `4` Estado 2 = `96` símbolos (`0` Estado 3)**

### Estado 1 — Canônico Compartilhado (`>= 2` usos ativos)

| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `msl_two_sum` | `native/src/core/metal/scar_metal_common.metal.inc` | MSL | Soma compensada Knuth `float2` |
| `msl_two_prod` | `native/src/core/metal/scar_metal_common.metal.inc` | MSL | Produto exato FMA `float2` |
| `msl_dd_add` | `native/src/core/metal/scar_metal_common.metal.inc` | MSL | Adição *double-float* 48-bit |
| `msl_add_scaled_2e_f32` | `native/src/core/metal/scar_metal_common.metal.inc` | MSL | Adição escalada `2^E` FTZ-imune em MSL |
| `msl_pow2_scales_from_amax_bits_2e` | `native/src/core/metal/scar_metal_common.metal.inc` | MSL | Extração de escalas `2^E` por bit-max `uint` 100% FTZ-imune até `2^-149` |
| `msl_ldexp_2e_ftz_safe` | `native/src/core/metal/scar_metal_common.metal.inc` | MSL | Escalonamento puro `val * 2^shift_e` com fast-path `0.0-ULP` inteiro puro em faixa normal (`[-254, +254]`, `+0.0f` bit-exato para `-0.0f`) e fallback IEEE-754 RNE FTZ-imune até `2^-149` |
| `msl_scale_2e_ftz_safe` | `native/src/core/metal/scar_metal_common.metal.inc` | MSL | Escalonamento `2^E` rápido em faixa normal + bit-exato FTZ-imune em `\|shift_e\| > 118` ou entrada/saída subnormal |
| `msl_f16_to_f32` | `native/src/core/metal/scar_metal_common.metal.inc` | MSL | Decodificador IEEE-754 binary16 -> binary32 em MSL |
| `msl_f16_to_f32_finite` | `native/src/core/metal/scar_metal_common.metal.inc` | MSL | Conversão escalar `0.0-ULP` `ushort` FP16 -> `float` finito (zera `±0`/NaN/Inf; `scar_codec_shaders.metal` + `scar_qw4_shaders.metal`) |
| `msl_fma_dot4` | `native/src/core/metal/scar_metal_common.metal.inc` | MSL | Produto interno FP32 4-lanes explícito `fma()` (`4` `ffma` vs `8` `fmul+fadd` sob `-fno-fast-math`, `scar_titan_shaders.metal` + `scar_qw4_shaders.metal`) |
| `ScarGpuIndirectArgs` | `native/include/core/scar_gpu_abi_structs.inc` | All | Despacho indireto GPU (`12B`, `static_assert`) |
| `ScarGpuFrontendParams` | `native/include/core/scar_gpu_abi_structs.inc` | All | ABI Frontend + `F2 CSR` (`48B`) |
| `ScarGpuGemmParams` | `native/include/core/scar_gpu_abi_structs.inc` | All | ABI GEMM `E8+Ternário` (`32B`) |
| `ScarGpuGemmPreMeta` | `native/include/core/scar_gpu_abi_structs.inc` | All | ABI metadados por linha do pré-estágio 1-TG GEMM `2^E` (`16B`, `static_assert`) |
| `ScarGpuBusParams` | `native/include/core/scar_gpu_abi_structs.inc` | All | ABI `SCache` + `WY` + `Biorth` + `uscar_byte_len` (`112B`) |
| `ScarGpuFlowPrepParams` | `native/include/core/scar_gpu_abi_structs.inc` | All | ABI preparação de condicionamento de fluxo (`32B`) |
| `ScarGpuCayleyMosParams` | `native/include/core/scar_gpu_abi_structs.inc` | All | ABI `Cayley–Woodbury + MoS` (`48B`) |
| `ScarGpuMixerParams` | `native/include/core/scar_gpu_abi_structs.inc` | All | ABI `BlockCayley` harmonic mixer (`16B`) |
| `ScarGpuHeadParams` | `native/include/core/scar_gpu_abi_structs.inc` | All | ABI `SphericalCapSimplexHead` (`32B`) |
| `ScarGpuPoint3DParams` | `native/include/core/scar_gpu_abi_structs.inc` | All | ABI `PointScarFlow 3D` (`32B`) |
| `ScarGpuUscarQueryParams` | `native/include/core/scar_gpu_abi_structs.inc` | All | ABI consulta $\mathcal{O}(1)$ `.uscar v2` + guarda `uscar_byte_len` (`48B`) |
| `ScarGpuGjCayleyParams` | `native/include/core/scar_gpu_abi_structs.inc` | All | ABI `Cayley` no `Ghost-Jump` (`32B`) |
| `ScarGpuGhostJumpParams` | `native/include/core/scar_gpu_abi_structs.inc` | All | ABI `VirtualGhostJumpDelta` (`128B`, inclui `enable_scache_mh`) |
| `ScarGpuUScarBucketDir` | `native/include/core/scar_gpu_abi_structs.inc` | All | Diretório único de bucket `.uscar v2` (`64B`, typedef `UScarBucketDirEntry`) |
| `ScarGpuUScarMeta` | `native/include/core/scar_gpu_abi_structs.inc` | All | Metadado único de cartucho `.uscar v2` (`64B`, typedef `UScarCartridgeMeta`) |
| `ScarGpuSci2DGatherParams` | `native/include/core/scar_gpu_abi_structs.inc` | All | ABI gather $\mathcal{O}(1)$ `SC2DSCAR v2` (`96B`) |
| `ScarGpuSci2DQuantParams` | `native/include/core/scar_gpu_abi_structs.inc` | All | ABI batch Block-64 quantize `SC2DSCAR v2` (`32B`) |
| `ScarGpuSci2DEncPrepParams` | `native/include/core/scar_gpu_abi_structs.inc` | All | ABI preparação/Ruiz/pad64 de encode `SC2DSCAR v2` (`32B`) |
| `ScarGpuSci2DEncRecParams` | `native/include/core/scar_gpu_abi_structs.inc` | All | ABI reconstrução `rec_bits` para spikes CSR de encode `SC2DSCAR v2` (`32B`) |
| `ScarGpuNdGramParams` | `native/include/core/scar_gpu_abi_structs.inc` | All | ABI Gram espectral 3D `SCARNDv1` (`32B`) |
| `ScarGpuNdSynthParams` | `native/include/core/scar_gpu_abi_structs.inc` | All | ABI síntese 3D Tucker, `NAN_FIBER`, `POPCNT_NANMASK` & spikes3d `SCARNDv1` (`48B`) |
| `ScarGpuNdProjParams` | `native/include/core/scar_gpu_abi_structs.inc` | All | ABI projeção espectral Tucker 3D `SCARNDv1` (`16B`) |
| `ScarGpuNd3DSpike` | `native/include/core/scar_gpu_abi_structs.inc` | All | Registro único de spike 3D (`8B`, `flat_idx` + `exact_bits`) em `SCARNDv1` |
| `ScarGpuZarrPatchEntryU64` | `native/include/core/scar_gpu_abi_structs.inc` | All | Registro único de patch exato 64-bit (`16B`, typedef `ScarZarrPatchEntryU64`) em `SZR6 v2` |
| `ScarGpuSzr6UnpackParams` | `native/include/core/scar_gpu_abi_structs.inc` | All | ABI unpack 14-dtype & patches `SZR6 v2` (`32B`) |
| `ScarGpuObliqueProjParams` | `native/include/core/scar_gpu_abi_structs.inc` | All | ABI projetor oblíquo `Behrens–Scharf` em GPU (`16B`) |
| `ScarGpuBlockGemvParams` | `native/include/core/scar_gpu_abi_structs.inc` | All | ABI `64B` Block-GEMV estendido `SC2DSCAR v2` |
| `scar_metal_load_library_domain` | `native/src/core/metal/scar_metal_loader.h` | ObjC++ | Carregador AOT `.metallib` único por domínio com fallback JIT `MTLMathModeSafe` |
| `scar_metal_has_loader_env_override` | `native/src/core/metal/scar_metal_loader.h` | ObjC++ | Predicado único de overrides env do loader Metal (`FORCE_JIT`/`FORCE_EMBEDDED`/`METALLIB_PATH`/`SHADER_PATH`/`LOG_LOAD`) para bypass de contexto compartilhado |
| `scar_metal_lib_has_required_fns` | `native/src/core/metal/scar_metal_loader.h` | ObjC++ | Validador de funções obrigatórias em `MTLLibrary` (AOT e JIT) |
| `scar_metal_expand_jit_includes` | `native/src/core/metal/scar_metal_loader.h` | ObjC++ | Expansor `once-per-TU` comment-aware de `#include "*.inc"` para MSL JIT |
| `scar_metal_probe_device_available` | `native/src/core/metal/scar_metal_loader.h` | `Metal` | Sonda única `MTLCreateSystemDefaultDevice` + `newCommandQueue` compartilhada pelos 3 dylibs Metal |
| `scar_metal_make_pso_common` | `native/src/core/metal/scar_metal_loader.h` | ObjC++ | Construtor único de `MTLComputePipelineState` compartilhado por `scar_metal_infer.mm`, `scar_scientific_metal.mm` e `scar_qw4_metal.mm` |
| `msl_frexp_ieee_bits` | `native/src/core/metal/scar_metal_common.metal.inc` | MSL | Extração bit-exata de expoente `2^E` em MSL |
| `msl_fwht64_simd32_norm` | `native/src/core/metal/scar_metal_common.metal.inc` | MSL | `FWHT-64` 32-lane SIMD normalizada prescale-safe |
| `msl_tg_reduce_sum` | `native/src/core/metal/scar_metal_common.metal.inc` | MSL | Redução threadgroup soma FP32 |
| `msl_num_simdgroups` | `native/src/core/metal/scar_metal_common.metal.inc` | MSL | Contador único `(tg_size > 0u) ? ((tg_size + 31u) >> 5u) : 1u` de SIMD groups ativos por threadgroup |
| `msl_tg_reduce_max` | `native/src/core/metal/scar_metal_common.metal.inc` | MSL | Redução threadgroup máximo FP32 |
| `msl_tg_reduce_min_uint` | `native/src/core/metal/scar_metal_common.metal.inc` | MSL | Redução threadgroup mínimo `uint` para desempate/limites determinísticos |
| `msl_tg_reduce_max_uint` | `native/src/core/metal/scar_metal_common.metal.inc` | MSL | Redução threadgroup máximo `uint` 100% FTZ-imune para bit-max IEEE-754 |
| `msl_tg_reduce_sum_dd` | `native/src/core/metal/scar_metal_common.metal.inc` | MSL | Redução threadgroup soma *double-float* 48-bit |
| `msl_safe_state_cos_dev` | `native/src/core/metal/scar_metal_common.metal.inc` | MSL | Cosseno seguro `2^E` cooperativo em memória device |
| `msl_tsallis15_bisect_tau_generic` | `native/src/core/metal/scar_metal_common.metal.inc` | MSL | Template único de bisseção $\tau^*$ `Tsallis-1.5` (`_tg` e `_dev`) |
| `msl_tsallis15_probs_generic` | `native/src/core/metal/scar_metal_common.metal.inc` | MSL | Template único `Tsallis-1.5` (`_tg` e `_dev`) |
| `msl_uscar_v2_query_row_o1` | `native/src/core/metal/scar_metal_common.metal.inc` | MSL | Template único de consulta `.uscar v2` (`SCache` e `Ghost-Jump`, `2×`) |
| `scar_metal_commit_and_wait_common` | `native/src/core/metal/scar_metal_loader.h` | ObjC++ | Commit/wait/status `MTLCommandBufferStatusCompleted` único |
| `msl_fwht64_load_norm_simd32` | `native/src/core/metal/scar_metal_common.metal.inc` | MSL | Carga + Rademacher + `FWHT-64` normalizado SIMD32 em tile SRAM |
| `msl_e8_octad_dot8_generic` | `native/src/core/metal/scar_metal_common.metal.inc` | MSL | Produto interno de octade `Gosset E8` templated `<SanitizeSrc, SrcPtr>` |
| `msl_unscale_bilateral_2e_f32` | `native/src/core/metal/scar_metal_common.metal.inc` | MSL | Unscale bilateral 0-ULP FP64-equivalente `uint64` puro |
| `msl_unscale_row_2e_f32` | `native/src/core/metal/scar_metal_common.metal.inc` | MSL | Desescalador de linha Ruiz `0.0-ULP` (`cm=1`, fast-path 3-op IEEE-754 normal + fallback `msl_unscale_bilateral_2e_f32`) compartilhado por `core`/`codec`/`titan`/`poc` |
| `msl_tg_cdf_tile_step` | `native/src/core/metal/scar_metal_common.metal.inc` | MSL | Passo cooperativo de varredura CDF por tile `Tsallis-1.5 + Noble-8 QMC` |
| `SCAR_MTL_INTERNAL` | `native/src/core/metal/scar_metal_loader.h` | ObjC++ | Atributo `__attribute__((visibility("hidden")))` único para structs/helpers internos cross-TU dos 3 dylibs Metal |
| `SCAR_METAL_RO_SHARED_OPTS` | `native/src/core/metal/scar_metal_loader.h` | ObjC++ | Opções `MTLResourceStorageModeShared \| MTLResourceHazardTrackingModeUntracked` para buffers imutáveis de pesos/LUTs Zero-Copy |
| `SCAR_METAL_GEMM_DIRECT_N_MAX` | `native/src/core/metal/scar_metal_loader.h` | ObjC++ | Limiar `64u` de linhas para despacho 2D + pré-estágio 1-TG Zero-Sync em `scar_metal_infer.mm` |
| `SCAR_METAL_ZC_HARD_WIN_CAP_BYTES` | `native/src/core/metal/scar_metal_loader.h` | ObjC++ | Teto rígido `2 GiB` por janela `MTLBuffer bytesNoCopy` multi-janela `mmap` |
| `SCAR_METAL_ZC_MAX_WINDOWS` | `native/src/core/metal/scar_metal_loader.h` | ObjC++ | Teto anti-DoS `4096u` de janelas `MTLBuffer` por arquivo mapeado |
| `scar_metal_clamped_tg` | `native/src/core/metal/scar_metal_loader.h` | ObjC++ | Clamp portátil de `want` threads/TG ao múltiplo de `threadExecutionWidth <= maxTotalThreadsPerThreadgroup` |
| `scar_metal_clamped_tg_256` | `native/src/core/metal/scar_metal_loader.h` | ObjC++ | Clamp portátil de `SCAR_GPU_1D_BLOCK_256` delegando a `scar_metal_clamped_tg` |
| `scar_metal_encode_stage_common` | `native/src/core/metal/scar_metal_loader.h` | ObjC++ | Codificador único 1D/2D de estágio de pipeline com offsets explícitos |
| `scar_metal_encode_oblique_proj_into` | `native/src/core/metal/scar_metal_loader.h` | ObjC++ | Encoder Zero-Sync do projetor oblíquo `Behrens–Scharf`/`GoldenSlice` em `MTLComputeCommandEncoder` existente |
| `ScarMetalZcSpan` | `native/src/core/metal/scar_metal_loader.h` | ObjC++ | Descritor de intervalo `(off, len)` para fatiamento multi-janela sem partir tensores |
| `ScarMetalZcWindow` | `native/src/core/metal/scar_metal_loader.h` | ObjC++ | Janela `16 KiB`-alinhada `[start_off, end_off)` + `__strong id<MTLBuffer>` Zero-Copy (`7×`) |
| `ScarMetalZeroCopyFile` | `native/src/core/metal/scar_metal_loader.h` | ObjC++ | Contêiner RAII ARC-safe de `mmap` multi-janela `<= min(maxBufferLength/2, 2 GiB)` |
| `scar_metal_zc_default_window_cap` | `native/src/core/metal/scar_metal_loader.h` | ObjC++ | Fonte única do teto padrão de janela `min(maxBufferLength/2, 2 GiB)` alinhado a `page_sz` |
| `scar_metal_parse_env_u64_strict` | `native/src/core/metal/scar_metal_loader.h` | ObjC++ | Parser estrito fail-closed (somente dígitos, `1`/`0`/`-1`) de variáveis de ambiente `uint64_t` (`SCAR_METAL_ZC_WINDOW_BYTES` + `SCAR_METAL_MOE_LRU_*`) |
| `scar_metal_zc_parse_env_window_bytes` | `native/src/core/metal/scar_metal_loader.h` | ObjC++ | Parser estrito (somente dígitos, fail-closed) do override `SCAR_METAL_ZC_WINDOW_BYTES` |
| `scar_metal_zc_mmap_open` | `native/src/core/metal/scar_metal_loader.h` | ObjC++ | Abertura `mmap` preservando `MAP_SHARED` (`.uscar v2` GDPR/RRR) e `scar_mmap_open` |
| `scar_metal_zc_attach_single_window` | `native/src/core/metal/scar_metal_loader.h` | ObjC++ | Anexo monolítico Zero-Copy `<= maxBufferLength` para `.uscar v2` e arquivos pequenos |
| `scar_metal_zc_attach_windows_ex` | `native/src/core/metal/scar_metal_loader.h` | ObjC++ | Empacotador multi-janela Zero-Copy `16 KiB`-alinhado com `max_gap_bytes` (esparso seletivo sem cruzar lacunas de slabs MoE ou legado `SIZE_MAX`) |
| `scar_metal_zc_attach_windows` | `native/src/core/metal/scar_metal_loader.h` | ObjC++ | Empacotador guloso `16 KiB`-alinhado de janelas `MTLBuffer` sem partir descritores (`4×`, delega a `scar_metal_zc_attach_windows_ex(..., SIZE_MAX)`) |
| `scar_metal_zc_resolve` | `native/src/core/metal/scar_metal_loader.h` | ObjC++ | Resolvedor $\mathcal{O}(\log W)$ `lower_bound` overflow-safe `(byte_off, byte_len) -> (MTLBuffer, rel_off)` |
| `scar_metal_clamped_tg_simd32` | `native/src/core/metal/scar_metal_loader.h` | ObjC++ | Clamp portável `<= want` múltiplo de `32` (`0` fail-closed se `pso == nil` ou `< 32`) compartilhado por kernels SIMD-32 em Metal |
| `scar_metal_clamped_tg_256_simd32` | `native/src/core/metal/scar_metal_loader.h` | ObjC++ | Wrapper `want = 256` sobre `scar_metal_clamped_tg_simd32` compartilhado por `pso_uscar_query` (Titan/PoC) e testes Metal |
| `scar_metal_clamped_tg_prefer_simd32` | `native/src/core/metal/scar_metal_loader.h` | ObjC++ | Clamp `<= want` preferindo múltiplo de `32` com fallback automático para `scar_metal_clamped_tg` (`6p`, `6b` chunked) |
| `scar_metal_clamped_tg_256_prefer_simd32` | `native/src/core/metal/scar_metal_loader.h` | ObjC++ | Wrapper `want = 256` sobre `scar_metal_clamped_tg_prefer_simd32` (`k_scache_bus_o1_scan`, `6a`, `6b`, `6c`, `6c_chunk` e testes Metal) |
| `SCAR_MSL_USCAR_MAX_SG` | `native/src/core/metal/scar_metal_common.metal.inc` | MSL | Teto `16u` de SIMD-groups cooperativos em `msl_uscar_v2_query_row_o1` |
| `SCAR_MSL_USCAR_BKT_WORDS` | `native/src/core/metal/scar_metal_common.metal.inc` | MSL | Capacidade `SCAR_MSL_USCAR_MAX_SG * SCAR_USCAR_TOP_M_MAX` (`96u`) de `s_bkt_u` em `scar_metal_common.metal.inc` e `scar_titan_shaders.metal` |
| `msl_tg_tsallis15_select_qmc_generic` | `native/src/core/metal/scar_metal_common.metal.inc` | MSL | Template único `<ProbsPtr>` seletor cooperativo `Tsallis-1.5 + Noble-8 QMC` (`device` full-vocab + `threadgroup` SRAM em `k_qw4_tsallis15_stage3`) |
| `msl_tg_tsallis15_select_qmc_u32` | `native/src/core/metal/scar_metal_common.metal.inc` | MSL | Wrapper `device const float*` sobre `msl_tg_tsallis15_select_qmc_generic` (`k_head_tsallis15_readout` + fallback `k_qw4_tsallis15_stage3`) |
| `msl_top8_insert_f32` | `native/src/core/metal/scar_metal_common.metal.inc` | MSL | Inserção ordenada Top-8 em registradores por thread (`msl_apply_cap_gain_and_zmax_dev`, `msl_top8_margin_tg_top8`, `k_qw4_tsallis15_stage1`) |
| `msl_top8_extract_margin_f32` | `native/src/core/metal/scar_metal_common.metal.inc` | MSL | Extrator cooperativo overflow-safe de margem `m_8` sobre Top-8 local (`msl_apply_cap_gain_and_zmax_dev`, `msl_top8_margin_tg_top8`) |
| `msl_sanitize_f32` | `native/src/core/metal/scar_metal_common.metal.inc` | `MSL` | Sanitizador MSL FP32 (`NaN -> 0`, `±Inf -> ±FLT_MAX`) |

### Estado 2 — Uso Único em Header/Shader Compartilhado (`<= 1` consumidor ativo)

| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `SCAR_MSL_FTZ_SAFE_EXP_MAX` | `native/src/core/metal/scar_metal_common.metal.inc` | `118`, `2×` interno em `msl_scale_2e_ftz_safe`; promover no 2º uso direto |
| `scar_metal_inc_name_is_safe` | `native/src/core/metal/scar_metal_loader.h` | Validador fail-closed de nome `.inc` (sem `/`, `\`, `..`, `.` inicial ou NUL), `1×` em `scar_metal_expand_jit_includes` |
| `SCAR_MSL_NEED_INFER_COMMON` | `native/src/core/metal/scar_metal_common.metal.inc` | Guarda de compilação que omite helpers de inferência + `.uscar v2` do domínio `scar_codec` (`#define` em `scar_{titan,qw4}_shaders.metal`) |
| `msl_safe_state_dot_dev` | `native/src/core/metal/scar_metal_common.metal.inc` | Produto interno cooperativo 1-pass `2^E`-seguro em device, `1×` em `msl_uscar_v2_query_row_o1` |

### Estado 3 — Dívida DRY Aberta

- **0 itens.**
