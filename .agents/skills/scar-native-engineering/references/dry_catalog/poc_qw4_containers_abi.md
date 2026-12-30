# Catálogo DRY — PoC Qwen4 (Paper 2b) — `scar_qw4_containers.h`, `scar_qw4_gpu_abi.inc` & `scar_qw4_math.inc` (SLAB/SGM/M2)

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `POC2`** · **`231` Estado 1 + `10` Estado 2 = `241` símbolos (`0` Estado 3)**

### Estado 1 — Canônico Compartilhado (`>= 2` usos ativos)

| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `SCAR_QW4_STATE_FLAG_BIORTH_FP16` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Bit `0x0020u` de `SCARQW4S v2` sinalizando `BIORTH_FP16` com payload `sc_bkvexp` Law-1 validado |
| `ScarQw4RingBankSpec` | `native/include/ai/poc/scar_qw4_gpu_abi.inc` | All | Descritor ABI 16B de `ScarRingBank` (`offset, cap, policy_flags, pad0`) compartilhado em todos os backends e `SCARQW4S v2` |
| `scar_core_qw4_gemv_num_tiles` | `native/include/ai/poc/scar_qw4_math.inc` | All | Contagem exata de tiles `FWHT-64/512/1024` de um `ScarGpuBlockGemvParams` |
| `scar_core_qw4_sgm_row_mw_mul_f32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Limitante superior exato por modo (`0..9`) de `\|w_lat\|` na guarda de Hölder SGM (`8.0`/`3.25`/`2.0`/`2.5`/`3.625`/`4.5`/`4.0`/`3.5`) |
| `ScarGpuMoeRouteParams` | `native/include/ai/poc/scar_qw4_gpu_abi.inc` | All | ABI `32B` roteamento MoE Top-K `<= 8` `Tsallis-1.5` |
| `ScarGpuDeltaNetStepParams` | `native/include/ai/poc/scar_qw4_gpu_abi.inc` | All | ABI `48B` passo recorrente `Gated DeltaNet` $\mathcal{O}(1)$ zero-`eps` |
| `ScarGpuEngramFuseParams` | `native/include/ai/poc/scar_qw4_gpu_abi.inc` | All | ABI `32B` fusão Layer-1 PLE/Engram `SCARENG1` |
| `ScarGpuQw4SampleParams` | `native/include/ai/poc/scar_qw4_gpu_abi.inc` | All | ABI `48B` amostragem `Tsallis-1.5` + `m_8` auto-temp + reativo + `0xFFFFFFFFu` vácuo + `Noble-8 QMC` |
| `ScarGpuMoeExpertSlot` | `native/include/ai/poc/scar_qw4_gpu_abi.inc` | All | ABI `80B` slot pré-indexado de especialista (`pool_idx` multi-pool `0..3`) em `LayerMoESlab` para despacho GPU-only Zero-Sync |
| `ScarGpuQw4ScacheParams` | `native/include/ai/poc/scar_qw4_gpu_abi.inc` | All | ABI `96B` passo `SCache MH` $\mathcal{O}(1)$ (`W_fast` + `ScarRingBank` + `Pinned Sinks` + `BiorthDualWheel` LOO + fase `SO(2)` + `bank_cfg`) |
| `ScarGpuQw4ElemParams` | `native/include/ai/poc/scar_qw4_gpu_abi.inc` | All | ABI `32B` unificada para `2^E` RMS, porta $C^1$, residual, acumulação MoE, SCache, `CALIB_ACCUM`, `MOE_WARM_COUNT`, `RAW_ACT`, `HC4_CONTRACT_RMS_2E` e `RES_ADD_HC_RMS_2E` |
| `ScarGpuMoeGemmChunk` | `native/include/ai/poc/scar_qw4_gpu_abi.inc` | All | ABI `16B` descritor de micro-chunk MoE (`slot_idx`, `start_assign`, `t_cnt`, `flags`) emitido por `k_qw4_moe_group_sort` |
| `ScarGpuMoeGroupSortParams` | `native/include/ai/poc/scar_qw4_gpu_abi.inc` | All | ABI `48B` parâmetros de agrupamento bitônico GPU-side + geração de `ScarGpuIndirectArgs[6]` |
| `SCAR_MOE_MAX_TOPK` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto canônico `8u` de MoE Top-K para PoC externa (`SCAR_MOS_MAX_TOPK = 4u` soberano intocado) |
| `SCAR_QW4_VACUUM_TOKEN_SENTINEL` | `native/include/ai/poc/scar_qw4_math.inc` | All | Sentinela `0xFFFFFFFFu` de vácuo/abstenção epistêmica em vocabulários `uint32_t` (`V=248320`) |
| `SCAR_QW4_RECENT_RING_CAP` | `native/include/ai/poc/scar_qw4_math.inc` | All | Capacidade fixa `64u` do anel anti-loop recente de tokens Qw4 |
| `SCAR_QW4_SAMP_NUM_TGS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Grade canônica `64u` TGs para estágios paralelos 1–2 do sampler `Tsallis-1.5` |
| `SCAR_QW4_SAMP_MAX_CANDS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Capacidade SRAM `1024u` de candidatos filtrados no sampler `Tsallis-1.5` com fallback full-vocab |
| `SCAR_QW4_PREFILL_MAX_BATCH` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto canônico `128u` de lote de prompt prefill |
| `SCAR_QW4_GEMM_TM` | `native/include/ai/poc/scar_qw4_math.inc` | All | Largura de micro-tile de tokens `8u` para `k_qw4_block_gemm` + `k_qw4_moe_group_sort` |
| `SCAR_QW4_RAW_GEMM_TM` | `native/include/ai/poc/scar_qw4_math.inc` | All | Largura de micro-tile de tokens `8u` para `k_qw4_raw_f16_gemm` |
| `SCAR_QW4_GEMV_ROWS_PER_TG` | `native/include/ai/poc/scar_qw4_math.inc` | All | Largura canônica `8u` linhas/TG (`2` linhas/SIMDgroup) para `k_qw4_block_gemv` e CUDA `k_qw4_raw_f16_gemv` (Metal `k_qw4_raw_f16_gemv` usa `SCAR_QW4_RAW_GEMV_ROWS_PER_TG = 16u`) |
| `SCAR_QW4_GEMM_ROWS_PER_TG` | `native/include/ai/poc/scar_qw4_math.inc` | All | Largura canônica `4u` linhas/TG (`1` linha/SIMDgroup) para `k_qw4_block_gemm` e `k_qw4_raw_f16_gemm` |
| `SCAR_QW4_SGM_TM` | `native/include/ai/poc/scar_qw4_math.inc` | All | Largura de tile `64u` tokens/TG do kernel `k_qw4_block_gemm_i4_sgm` e `k_qw4_moe_group_sort` |
| `SCAR_QW4_SGM_ROWS_PER_TG` | `native/include/ai/poc/scar_qw4_math.inc` | All | Largura `64u` linhas/TG (`4` SGs × `32x32` ou `4×1` `16x32` half-skip) de `k_qw4_block_gemm_i4_sgm` |
| `SCAR_QW4_SGM_RAW_TM` | `native/include/ai/poc/scar_qw4_math.inc` | All | Largura de tile `32u` tokens/TG de `k_qw4_raw_f16_gemm_sgm` |
| `SCAR_QW4_SGM_RAW_ROWS_PER_TG` | `native/include/ai/poc/scar_qw4_math.inc` | All | Largura `32u` linhas/TG (`4` SGs × `16x16`, `<= 16 KiB` SRAM) de `k_qw4_raw_f16_gemm_sgm` preservando `32` TGs em `hc_down [256×8192]` |
| `SCAR_QW4_SGM_HOLDER_REL_TOL_F32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Tolerância relativa `5.0e-4f` (~meio-ULP FP16 `< 1e-3`) da guarda Hölder por célula (`scar_core_qw4_sgm_holder_fail_f32`) |
| `SCAR_QW4_SGM_HOLDER_MIN_ABS_BITS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Piso `0x08800000u` (`2^-110`, FTZ-imune em Apple AGX) de `\|raw_v\|` na guarda Hölder por célula (`scar_core_qw4_sgm_holder_fail_f32`) |
| `SCAR_QW4_SGM_MAX_XROT_ABS_F32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Limitante exato `32.0f` (`sqrt(1024)`) de `\|x_rot\|` passado a `scar_core_qw4_sgm_holder_fail_f32` contra flush subnormal FP16 de pesos rotacionados `W` |
| `scar_core_qw4_sgm_holder_fail_f32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Guarda Hölder Law-7 por célula bit-level FTZ-imune (NaN/Inf/negativo/`±0.0`/subnormal/overflow; cobre também `row_wsub` via `SCAR_QW4_SGM_MAX_XROT_ABS_F32`) |
| `SCAR_QW4_MOE_MAX_ASSIGN` | `native/include/ai/poc/scar_qw4_math.inc` | All | Capacidade fixa `1024u` (`128 * 8`) de atribuições MoE por lote |
| `SCAR_QW4_MOE_SORT_EID_SHIFT` | `native/include/ai/poc/scar_qw4_math.inc` | All | Deslocamento `10u` (`log2(SCAR_QW4_MOE_MAX_ASSIGN)`) para empacotamento `(eid << 10) \| (b << 3) \| k` em `k_qw4_moe_group_sort` + `static_assert` em `scar_qw4_metal.mm` |
| `SCAR_QW4_MOE_IND_PREP_GU` | `native/include/ai/poc/scar_qw4_math.inc` | All | Índice indireto `0u` de `k_qw4_gemv_prep_tiles` MoE `gate_up` |
| `SCAR_QW4_MOE_IND_SCAR_GU` | `native/include/ai/poc/scar_qw4_math.inc` | All | Índice indireto `1u` de `k_qw4_gemv_prep_scar` MoE `gate_up` |
| `SCAR_QW4_MOE_IND_GU` | `native/include/ai/poc/scar_qw4_math.inc` | All | Índice indireto `2u` de `k_qw4_block_gemm` MoE `gate_up` |
| `SCAR_QW4_MOE_IND_PREP_DN` | `native/include/ai/poc/scar_qw4_math.inc` | All | Índice indireto `3u` de `k_qw4_gemv_prep_tiles` MoE `down` |
| `SCAR_QW4_MOE_IND_SCAR_DN` | `native/include/ai/poc/scar_qw4_math.inc` | All | Índice indireto `4u` de `k_qw4_gemv_prep_scar` MoE `down` |
| `SCAR_QW4_MOE_IND_DN` | `native/include/ai/poc/scar_qw4_math.inc` | All | Índice indireto `5u` de `k_qw4_block_gemm` MoE `down` |
| `SCAR_QW4_MOE_IND_COUNT` | `native/include/ai/poc/scar_qw4_math.inc` | All | Contagem canônica `6u` de slots `ScarGpuIndirectArgs` |
| `scar_core_qw4_gemv_tile_w` | `native/include/ai/poc/scar_qw4_math.inc` | All | Largura canônica de tile Block-GEMV (`64` ou `fwht_width` em `FWHT_WIDE`) |
| `scar_qw4_validate_moe_slab` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Validador Law-1 de `LayerMoESlab` contíguo (`< 2 GiB`, spans disjuntos, sem `(expert_id, proj_kind)` duplicado) |
| `scar_qw4_view_bind` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Binder fail-closed Law-1 + dual CRC32 + alinhamento 16 KiB do container `SCARQW41` |
| `scar_qw4_view_find_tensor` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Busca alignment-safe por `tensor_id` em `ScarQw4View` |
| `scar_qw4_writer_begin` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Abertura atômica (`scar_open_unique_tmp_fd`, `O_EXCL`/`O_NOFOLLOW`) do escritor streaming `SCARQW41` |
| `scar_qw4_writer_append_tensor` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Append 64B-alinhado com CRC32 incremental e validação `LayerMoESlab` no escritor `SCARQW41` |
| `scar_qw4_writer_commit` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Selagem 16 KiB + `hdr_crc32` + `fsync` + `rename` atômico do escritor `SCARQW41` |
| `scar_engram_view_bind` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Binder fail-closed 64-bit Law-1 do container `SCARENG1` (`E8` `20 B/row` / `E8-MS` `24 B/row`, zero `% 0`) |
| `SCAR_ENGRAM_MAGIC` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Assinatura mágica 8B `"SCARENG1"` do container PLE/Engram |
| `SCAR_ENGRAM_VERSION` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Versão `1u` do container `SCARENG1` |
| `SCAR_ENGRAM_FLAG_MULTISHELL` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Flag `0x0001u` de modo `E8-MultiShell` (`12 B/blk64` vs `10 B/blk64`) em `SCARENG1` |
| `SCAR_ENGRAM_MAX_HEADS` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++/CUDA | Teto canônico `32u` de cabeças N-grama em `SCARENG1` |
| `SCAR_ENGRAM_MAX_ROW_DIM` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++/CUDA | Teto canônico `65536u` de `row_dim` em `SCARENG1` |
| `ScarEngramHeaderV1` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Cabeçalho binário 64B Law-1 de `SCARENG1` |
| `ScarEngramView` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | View validada de metadados e linhas empacotadas `SCARENG1` |
| `scar_engram_encode_row_f32` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Codificador Block-64 `E8`/`E8-MS` + `signs64` + escala `FP16` de linha `SCARENG1` |
| `scar_engram_decode_row_o1_f32` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Decodificador O(1) alignment-safe Law-8 (`scar_ld_u16`, `FWHT-64` normalizado + `signs64`) de `SCARENG1` |
| `SCAR_ENGRAM_MAX_META_BYTES` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Capacidade máxima canônica `(3 + 2 * SCAR_ENGRAM_MAX_HEADS) * 8` da tabela de cabeças `SCARENG1` |
| `SCAR_ENGRAM_MAX_ROW_STRIDE_BYTES` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Stride máximo empacotado `(SCAR_ENGRAM_MAX_ROW_DIM / 64) * 12` de linha `SCARENG1` |
| `scar_engram_row_dim_valid` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++/CUDA | Predicado único `[64, SCAR_ENGRAM_MAX_ROW_DIM]` múltiplo de 64 de `row_dim` `SCARENG1` |
| `scar_engram_row_stride_bytes` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Calculador único `(row_dim / 64) * (is_ms ? 12 : 10)` de stride `SCARENG1` |
| `scar_engram_meta_bytes` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Calculador único `(3 + 2 * num_heads) * 8` de metadados `SCARENG1` |
| `scar_engram_head_span_valid` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++/CUDA | Validador único `hoff >= 0 && hvoc > 0 && uoff + uvoc <= num_entries` de cabeça `SCARENG1` |
| `SCAR_ENGRAM_READER_DEFAULT_MMAP_MAX_BYTES` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Limiar padrão `64 MiB` de fast-path `mmap` zero-alloc em `ScarEngramReader` |
| `SCAR_ENGRAM_READER_DEFAULT_CACHE_BYTES` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Orçamento fixo `O(1)` padrão `32 MiB` do cache 4-way `F_NOCACHE` de linhas `SCARENG1` |
| `ScarEngramReader` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Leitor unificado `O(1)` `SCARENG1` (`<= 64 MiB` `mmap` / `> 64 MiB` `F_NOCACHE` `pread` + cache 4-way 64-stripes) |
| `SCAR_ENGRAM_READER_INIT` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++/CUDA | Inicializador literal sentinela C11/C++20 (`fd = -1`, `mm.fd = -1`) de `ScarEngramReader` |
| `scar_engram_reader_init` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Inicializador seguro (`fd = -1`) de `ScarEngramReader` |
| `scar_engram_reader_open_ex` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Abertura parametrizada Law-1 + CRC32 streaming `1 MiB` de `ScarEngramReader` |
| `scar_engram_reader_open` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Abertura padrão (`64 MiB` mmap / `32 MiB` cache `F_NOCACHE`) de `ScarEngramReader` |
| `scar_engram_reader_decode_row_o1_f32` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Decodificador `O(1)` thread-safe `0.0-ULP` de linha `SCARENG1` via `ScarEngramReader` |
| `scar_engram_reader_close` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Fechamento seguro (`cache` + `fd` + `munmap`) de `ScarEngramReader` |
| `scar_engram_pack_to_buf` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Empacotador fail-closed com dual CRC32 e auto-validação do container `SCARENG1` |
| `scar_bpe_pack_to_buf` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Empacotador 64B-alinhado `uint32_t` com dual CRC32 do container `SCARBPE1` |
| `scar_bpe_view_bind` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Binder Law-1 de `SCARBPE1` (offsets não-decrescentes com suporte a lacunas finais, rejeita tokens vazios em merges, self-loop e pares duplicados) |
| `scar_bpe_view_build_cache` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++/CUDA | Construtor transacional do cache BPE persistente 61-bit (`4 MiB`, tabela hash de merges + especiais) em `ScarBpeView` |
| `scar_bpe_view_free_cache` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++/CUDA | Liberador idempotente do cache BPE persistente em `ScarBpeView` (chamar antes de `scar_mmap_close`) |
| `scar_bpe_decode_tokens` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Decodificador overflow-safe `uint32_t[] -> bytes` sobre `ScarBpeView` |
| `scar_bpe_encode_bytes` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Codificador determinístico `bytes -> uint32_t[]` com tabela hash de merges sobre `ScarBpeView` |
| `scar_safetensors_bind` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Parser puro C11 RFC-8259 (profundidade `<= 32`, `<= 64 MiB`) + Law-1 disjunção de `safetensors` |
| `scar_safetensors_open_mmap` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Abertura `mmap` segura (`scar_mmap_open`) + bind de arquivo `.safetensors` |
| `scar_safetensors_close` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Liberação segura de `ScarSafetensorsView` (`tensors` + `munmap`) |
| `scar_safetensors_find` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Busca exata por nome de tensor em `ScarSafetensorsView` |
| `scar_safetensors_read_f32` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Leitor Law-8 alignment-safe para `BF16`/`F16`/`F32`/`F64`/`F8_E4M3`/`F8_E5M2`/`I64`..`BOOL` |
| `scar_qw4_writer_abort` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Limpeza segura + `unlink` de tmp em falha do escritor `SCARQW41` |
| `scar_bpe_token_bytes` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Consulta O(1) de bytes por `token_id` em `ScarBpeView` |
| `scar_safetensors_dtype_bytes` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Largura em bytes dos dtypes `safetensors` |
| `scar_qw4_make_tensor_id` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Mapeamento bijetivo não-nulo `(layer_idx, sub_id) -> uint32_t tensor_id` |
| `scar_qw4_sub_is_hc_mat` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Predicado canônico dos 6 `sub_id` matriciais de Hyper-Connections (`{FINAL,ATTN,MLP}_HC_{DOWN,UP}`, excluindo `HC_*_INJECT`) |
| `scar_qw4_sub_allows_raw_f16_mat` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Allowlist canônica fail-closed dos 12 `sub_id` (`DN_IN_{A,B}`, `QSA_{K,V}_PROJ`, `EMBED_TOKENS`, `LM_HEAD`, `{FINAL,ATTN,MLP}_HC_{DOWN,UP}`) elegíveis a `RAW_FP16` dual (`scar-qw4-convert` + C99 + Metal + CUDA + testes) |
| `ScarMoeSlabEntryInput` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Entrada de blob `SC2DSCAR v2` para empacotamento em `LayerMoESlab` contíguo |
| `scar_qw4_pack_moe_slab_to_buf` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Empacotador `< 2 GiB` 64B-alinhado + auto-validador de `LayerMoESlab` |
| `ScarEngramStreamWriter` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Escritor streaming atômico 64-bit `SCARENG1` (`O_EXCL`/`O_NOFOLLOW` + CRC32 incremental + `fsync` + `rename`) |
| `scar_engram_writer_begin` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Inicialização atômica do escritor streaming `SCARENG1` (metadados 64B-alinhados + `lstat` anti-symlink) |
| `scar_engram_writer_append_rows_f32` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Append paralelo (`scar_parallel_chunks_run`) em blocos de 1024 linhas `E8`/`E8-MS` + CRC32 incremental |
| `scar_engram_writer_commit` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Selagem fail-closed (`rows_written == num_entries`, pad 64B, dual CRC32, `lseek(0)`, `fsync`, `rename`) |
| `scar_engram_writer_abort` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Limpeza segura + `unlink` de tmp em falha do escritor streaming `SCARENG1` |
| `scar_bpe_convert_hf_tokenizer_json` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Conversor offline `tokenizer.json -> SCARBPE1` (GPT-2 inverse `U+0100->0x00`, `added_tokens` raw UTF-8, `["a","b"]` & `"a b"`, lacunas) |
| `scar_safetensors_read_slice_f32` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Leitor alignment-safe de fatia arbitrária `[elem_offset .. +elem_count)` em `ScarSafetensorsView` (`scar_safetensors.c` + `scar-qw4-convert` + testes) |
| `scar_safetensors_read_i64` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Leitor exato 64-bit `I64` (`> 2^24` sem perda FP32) |
| `scar_core_engram_ngram_hash_u64` | `native/include/ai/poc/scar_qw4_math.inc` | All | Hash determinístico 64-bit de N-grama PLE/Engram |
| `scar_qw4_view_get_desc` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Leitor indexado alignment-safe de descritor `SCARQW41` |
| `SCAR_QW4_FAST_PDOT_MIN_BITS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Piso `0x33800000u` (`2^-24`) Law-7 anti-FTZ de Block-GEMV (`scar_qw4_shaders.metal` & `scar_qw4_cuda.cu`; Biorth DD usa `SCAR_BIORTH_DD_ABS_MIN_BITS`) |
| `ScarQw4StateHeaderV1` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Cabeçalho binário 128B Law-1 `SCARQW4S` de snapshot $\mathcal{O}(1)$ cross-backend C99 $\leftrightarrow$ Metal |
| `SCAR_QW4_STATE_MAX_STEP_IDX` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Teto causal fixo v1 `UINT32_MAX - 32ULL` de `step_idx` impedindo wraparound uint32 em snapshots `SCARQW4S` sem quebrar ABI v1 |
| `ScarQw4StateLayerDescV1` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Descritor binário 128B por camada do container `SCARQW4S` (DeltaNet + SCache + PLE) |
| `scar_qw4_state_validate_buf` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Validador standalone Law-1 + causal `step_idx` + finitude de buffer `SCARQW4S` |
| `ScarQw4DiskPrefixHeaderV1` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Cabeçalho binário 64B Law-1 `SCARQW4P v1` de prefixo persistente em disco com `tokens_crc32`, `model_geom_hash` e `uscar_fingerprint` |
| `scar_qw4_disk_prefix_validate_header` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Validador Law-1 de cabeçalho 64B `SCARQW4P v1` + disjunção de 3 spans |
| `scar_qw4_disk_prefix_validate_buf` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Validador completo Law-1 + CRC32 + coerência `step_idx == n_tokens` de buffer `SCARQW4P v1` |
| `SCAR_QW4_HC4_MEAN_SCALE_F32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Fator `0.25f` de média de 4 streams HC |
| `scar_qw4_validate_raw_tensor_bytes` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++/CUDA | Validador fail-closed de tensores brutos FP32/FP16/I64 |
| `SCAR_QW4_SAMP_META_WORDS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Contagem canônica `5u` de palavras `uint32_t` de `d_sample_meta` (`chosen, is_vac, supp, max_p, cap_m8`) |
| `SCAR_QW4_SAMP_FILTER_MARGIN_F32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Margem `2.0001f` do filtro exato `Tsallis-1.5` |
| `SCAR_QW4_FAST_TILE_E_SPAN` | `native/include/ai/poc/scar_qw4_math.inc` | All | Amplitude binária `64` em `2^E` do fast-path GEMV |
| `SCAR_QW4_FAST_BS_MIN_BITS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Piso `0x38800000u` (`2^-14`) de escala FP16 normal |
| `SCAR_QW4_FAST_PDOT_MAX_BITS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto `0x67800000u` (`2^+80`) anti-overflow `FWHT_WIDE` |
| `SCAR_QW4_RAW_FAST_ABS_LO_BITS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Piso `0x2B800000u` (`2^-40`) fast-path FP16 |
| `SCAR_QW4_RAW_FAST_ABS_HI_BITS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto `0x53800000u` (`2^+40`) fast-path FP16 |
| `SCAR_QW4_STATE_VERSION_V2` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Versão `2u` do container `SCARQW4S` com `ScarRingBank` particionado e omissão de bancos efêmeros |
| `scar_qw4_state_v2_pack_rsv0` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Empacotador `reserved[0]` de `SCARQW4S v2` |
| `scar_qw4_state_v2_num_banks` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Extrator de `num_banks` de `hdr.reserved[0]` em `SCARQW4S v2` |
| `scar_qw4_state_v2_persisted_slots` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Extrator de `persisted_slots` de `hdr.reserved[0]` em `SCARQW4S v2` |
| `scar_qw4_state_v2_biorth_buckets` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Extrator de `biorth_buckets` de `hdr.reserved[0]` em `SCARQW4S v2` |
| `SCAR_QW4_DISK_PREFIX_VERSION_V2` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Versão `2u` do container persistente `SCARQW4P v2` (`(tokens, route_ids)` + pareamento estrito `SCARQW4S v2`) |
| `scar_qw4_disk_prefix_calc_total_bytes_ex` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Calculadora 64B-alinhada overflow-safe `SCARQW4P v1/v2/v3` |
| `scar_qw4_disk_prefix_pack_buf_ex` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Empacotador auto-validado `SCARQW4P v1/v2/v3` com `route_ids_opt` + `route_tags_opt` e simulador causal |
| `SCAR_QW4_STATE_FLAG_RING_FP16` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Flag `0x02u` de `SCARQW4S v2` ativando `Ring K/V FP16` + `sc_rkvexp` |
| `SCAR_QW4_STATE_FLAG_RING_ELASTIC` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Flag `0x04u` de `SCARQW4S v2` ativando 2-Zonas elástico (Bank 0 / `EPHEMERAL` ThinkRing) + `sc_rbirth` mesmo em `nb==1` |
| `SCAR_QW4_STATE_FLAG_HAS_RING_TAG` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Flag `0x08u` de `SCARQW4S v2` ativando `sc_rtag` (`ArtifactRing` `SUPERSEDE`) |
| `SCAR_QW4_STATE_FLAG_BIORTH_SLIM` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Flag `0x10u` de `SCARQW4S v2` slim zero-poles com `sc_biorth_knorm` empacotado 32-bit |
| `SCAR_QW4_STATE_FLAG_V2_ACTIVE_MASK` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Máscara ativa `0x003Fu` (`HAS_ENGRAM \| RING_FP16 \| RING_ELASTIC \| HAS_RING_TAG \| BIORTH_SLIM \| BIORTH_FP16`) |
| `scar_qw4_disk_prefix_prepare_preamble_ex` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Construtor zero-copy de preâmbulo `SCARQW4P v1/v2/v3` com CRC32 encadeado sem clonar `snap_buf` |
| `SCAR_QW4_DISK_PREFIX_VERSION_V3` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Versão `3u` de `SCARQW4P` (`(tokens, route_ids, route_tags)` pareado com `SCARQW4S v2 HAS_RING_TAG`) |
| `scar_qw4_disk_prefix_expected_version` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Mapeador bijetivo `const ScarQw4StateHeaderV1* -> v1/v2/v3` |
| `scar_qw4_disk_prefix_key_bytes_u64` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Calculadora 64-bit overflow-safe de bytes de chave `4*n`/`5*n`/`9*n` |
| `ScarQw4StateLayerLayout` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Layout canônico 64B-alinhado de todos os segmentos de camada `SCARQW4S v1/v2` |
| `scar_qw4_state_calc_layer_layout` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Calculadora única de offsets/tamanhos de segmentos `SCARQW4S v1/v2` |
| `scar_bpe_encode_alloc_capped` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Codificador BPE `O(L log L)` single-pass com heap `uint64_t` (`2*L`) e cap estrito (`-2` over-cap, `-3` vazio/inencodável, `-1` OOM) |
| `SCAR_QW4_PREFIX_CACHE_MAX_TOKENS` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Teto canônico `262144u` (`256K`) de tokens de prefixo `SCARQW4P v1/v2/v3` + `PrefixCache` + `serve` |
| `SCAR_QW4_SAL_DECAY_MIN_F32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Piso canônico `0.9f` de `--sal-decay` |
| `SCAR_QW4_SAL_DECAY_MAX_F32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto canônico `0.99999f` de `--sal-decay` |
| `SCAR_QW4_MOE_GROUP_MAX_BATCH` | `native/include/ai/poc/scar_qw4_math.inc` | All | Janela cross-microbatch MoE `2048u` (teto ótimo `1024u` em Macs 16 GB, `M5-C3`) |
| `SCAR_QW4_MOE_GROUP_MAX_ASSIGN` | `native/include/ai/poc/scar_qw4_math.inc` | All | Capacidade `16384u` (`2048 * 8`) de atribuições MoE cross-microbatch |
| `SCAR_QW4_MOE_COUNT_SORT_MAX_E` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto `1024u` de especialistas para counting sort SRAM em `k_qw4_moe_group_sort` |
| `SCAR_QW4_SLAB_STREAM_MIN_S` | `native/include/ai/poc/scar_qw4_math.inc` | All | Limiar `128u` de tokens para streaming assíncrono contíguo `LayerMoESlab` |
| `SCAR_QW4_SGM_MIN_BATCH` | `native/include/ai/poc/scar_qw4_math.inc` | All | Limiar mínimo `4u` de batch para SGM `INT4` Apple7+ (`qw4_can_use_i4_sgm_batch` + `scar_qw4_agent.c`; `RAW_FP16` usa `SCAR_QW4_SGM_RAW_MIN_BATCH = 10u`) |
| `SCAR_QW4_SPEC_MAX_DRAFT` | `native/include/ai/poc/scar_qw4_math.inc` | All | Horizonte máximo `8u` de rascunho especulativo |
| `SCAR_QW4_SPEC_MAX_BATCH` | `native/include/ai/poc/scar_qw4_math.inc` | All | Lote máximo `9u` (`1 + MAX_DRAFT`) de verificação especulativa (`scar_qw4_engine.h` + `scar_qw4_agent.h` + `scar_qw4_metal.mm` + `scar_qw4_infer.c` + `scar_qw4_serve.c`/`27ai`) |
| `SCAR_QW4_SPEC_RING_CAP` | `native/include/ai/poc/scar_qw4_math.inc` | All | Janela circular `O(1)` `32768u` do rascunhador `ScarQw4TokenDrafter` |
| `scar_core_qw4_spec_draft_horizon` | `native/include/ai/poc/scar_qw4_math.inc` | All | Seletor adaptativo de horizonte especulativo via `match_len` + `m_8`/`max_prob` + vácuo |
| `scar_core_qw4_spec_accept_match` | `native/include/ai/poc/scar_qw4_math.inc` | All | Predicado único lossless de aceite especulativo |
| `SCAR_QW4_SC_CTRL_SPEC_Q15_STASH` | `native/include/ai/poc/scar_qw4_math.inc` | All | Bit `0x04000000u` ativando stash exato fail-closed dos drafts `sb >= 1` em `6c_chunk` + redução monoidal `k_qw4_scache_spec_q15_commit` |
| `SCAR_QW4_MOE_FAST_DECODE_MAX_BATCH` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto `32u` de janela MoE esparsa (`E >= 64`) para preferência `decode_wave` sobre SGM (`scar_core_qw4_moe_prefer_fast_decode`) |
| `scar_core_qw4_moe_prefer_fast_decode` | `native/include/ai/poc/scar_qw4_math.inc` | All | Predicado fonte-única de preferência `decode_wave` sobre SGM em janelas MoE esparsas `B < 32` (`E >= 64`, sem dividir `qw4_next_moe_indirect_win`) |
| `scar_core_qw4_elastic_single_bank_floor` | `native/include/ai/poc/scar_qw4_math.inc` | All | Piso elástico saturado anti-underflow para banco único ou `tail_len == 0` compartilhado por C99, Apple Metal e NVIDIA CUDA |
| `SCAR_QW4_RAW_GEMV_ROWS_PER_TG` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto `16u` linhas/TG (`4` linhas/SG em `rows >= 512`) de `k_qw4_raw_f16_gemv` |
| `scar_core_qw4_raw_gemv_rows_per_sg` | `native/include/ai/poc/scar_qw4_math.inc` | All | Seletor adaptativo `{1, 2, 4}` linhas/SG (`rows <= 256`, `257..511`, `>= 512`) de `k_qw4_raw_f16_gemv` saturando Apple Silicon |
| `scar_core_qw4_raw_gemv_rows_per_tg` | `native/include/ai/poc/scar_qw4_math.inc` | All | Largura adaptativa `{4, 8, 16}` linhas/TG de `k_qw4_raw_f16_gemv` |
| `SCAR_QW4_MAX_ROW_TGS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto canônico `32768u` de threadgroups/CTAs por eixo de linha (Metal & CUDA) |
| `scar_core_qw4_row_tgs_u32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Cálculo overflow-safe de threadgroups/CTAs por linha compartilhado por Metal & CUDA (nunca retorna `0u`) |
| `SCAR_QW4_SGM_LAT_F16_SCALE_EXP_MIN` | `native/include/ai/poc/scar_qw4_math.inc` | All | Piso `3u` (`2^-12`) de expoente FP16 normal para `E8`/`D4` em `k_qw4_block_gemm_i4_sgm` |
| `SCAR_QW4_SGM_BLOCK_MIN_ROWS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Piso `16u` de linhas para despacho `k_qw4_block_gemm_i4_sgm` |
| `SCAR_QW4_SGM_BLOCK_MIN_BPR` | `native/include/ai/poc/scar_qw4_math.inc` | All | Piso `4u` (`padded_cols >= 256`) de blocos por linha para amortização de barreiras SGM |
| `SCAR_QW4_SGM_MOE_MIN_BATCH` | `native/include/ai/poc/scar_qw4_math.inc` | All | Limiar `16u` de tokens em janela MoE agrupada para despacho SGM |
| `SCAR_QW4_ELEM_MODE_CALIB_ACCUM` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `11u` Zero-Sync `2^E` de acumulação empírica `SCARQW4C` em `k_qw4_elem_op` |
| `SCAR_QW4_ELEM_MODE_MOE_WARM_COUNT` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `12u` Zero-Atomic de acumulação multi-janela de frequências MoE para warm-up `S3-FIFO` em `k_qw4_elem_op` |
| `SCAR_QW4_ELEM_MODE_RAW_ACT` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `13u` in-place `2^E` alpha + ativação `SCAR_QW4_RAW_ACT_*` em `k_qw4_elem_op` (reutilizando `msl_qw4_raw_f16_epilogue` / `qw4_cu_raw_f16_epilogue` em HC-INT4) |
| `SCAR_QW4_ELEM_MODE_HC4_CONTRACT_RMS_2E` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `14u` fundido `hc=4` contração + `RMSNorm 2^E` (`Grid=(1,B,1)`) em `k_qw4_elem_op` |
| `SCAR_QW4_ELEM_MODE_RES_ADD_HC_RMS_2E` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `15u` fundido `res_add` in-place + `HC RMSNorm 2^E` (`Grid=(hc,B,1)`) em `k_qw4_elem_op` |
| `SCAR_QW4_PREP_AUX0_C1_GATE_MUL_BIT` | `native/include/ai/poc/scar_qw4_math.inc` | All | Bit `31` (`0x80000000u`) de `ep.aux0` fundindo `C^1 gate_mul` em `prep_tiles{,_blk64}` |
| `scar_core_qw4_prep_aux0_c1_gate_mul` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator de bit `SCAR_QW4_PREP_AUX0_C1_GATE_MUL_BIT` em `ep.aux0` |
| `scar_core_qw4_prep_aux0_slot` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator de índice de slot direto (`aux0 & ~0x80000000u`) preservando bit `31` |
| `scar_core_qw4_pack_res_hc_rms_aux0` | `native/include/ai/poc/scar_qw4_math.inc` | All | Empacotador `(has_inj, has_w)` de `ep.aux0` para `SCAR_QW4_ELEM_MODE_RES_ADD_HC_RMS_2E` |
| `scar_core_qw4_res_hc_rms_has_inj` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator bit `0` (`has_inj`) de `ep.aux0` em `k_qw4_elem_op` Modo `15` e `Gate 50a` |
| `scar_core_qw4_res_hc_rms_has_w` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator bit `1` (`has_w`) de `ep.aux0` em `k_qw4_elem_op` Modo `15` e `Gate 50a` |
| `SCAR_QW4_GEMV_I4_WIDE_ROWS_PER_TG` | `native/include/ai/poc/scar_qw4_math.inc` | All | Largura `2u` linhas/TG (`64` lanes/linha) de `k_qw4_block_gemv_i4_wide` |
| `scar_core_qw4_use_i4_wide_gemv` | `native/include/ai/poc/scar_qw4_math.inc` | All | Predicado fonte-única host+GPU de elegibilidade `INT4_BLK64` wide-col short-row para `k_qw4_block_gemv_i4_wide` |
| `SCAR_QW4_HC_FUSED_PREP_MAX_COLS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto `256u` colunas / SRAM para `k_qw4_hc_raw_act_prep_fused` (`scar_core_qw4_can_fuse_hc_raw_act_prep` + `s_xm`/`s_xe` MSL) |
| `scar_core_qw4_can_fuse_hc_raw_act_prep` | `native/include/ai/poc/scar_qw4_math.inc` | All | Predicado fonte-única host+GPU fail-closed (`cols <= bpr*64`, `INT4_BLK64`, não-`FWHT_WIDE`) de `k_qw4_hc_raw_act_prep_fused` |
| `SCAR_QW4_DN_B1_MAX_HEAD_DIM` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto `256u` dimensão de cabeça `kd`/`vd` para `MslQw4DnB1Sram` e `scar_core_qw4_can_fuse_dn_conv_recur` |
| `SCAR_QW4_DN_B1_MAX_CONV_K` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto `16u` kernel causal Conv1d para `msl_qw4_deltanet_recur_b1_impl<true>` e `scar_core_qw4_can_fuse_dn_conv_recur` |
| `scar_core_qw4_can_fuse_dn_conv_recur` | `native/include/ai/poc/scar_qw4_math.inc` | All | Predicado fonte-única host+GPU fail-closed de geometria `B=1` para `k_qw4_deltanet_conv_recur_fused` |
| `SCAR_QW4_MAX_LAYERS` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Teto canônico `1024u` de camadas em containers/ferramentas Qw4 (`SCARQW41`, `SCARQW4S`, `SCARQW4C`, `scar-qw4-convert`) |
| `SCAR_QW4_MAX_DIM` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Teto canônico `65536u` de `d_model`/linhas raw I64 em containers/ferramentas Qw4 (`SCARQW41`, `SCARQW4S`, `SCARQW4C`) |
| `SCAR_QW4_MAX_EXPERTS` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Teto canônico `4096u` de especialistas por camada em containers/ferramentas Qw4 (`SCARQW41`, `LayerMoESlab`, `SCARQW4C`) |
| `SCAR_QW4_CALIB_MAGIC` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Magic 8B `"SCARQW4C"` do container Law-1 de calibração empírica |
| `SCAR_QW4_CALIB_VERSION` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Versão `1u` do container `SCARQW4C` |
| `SCAR_QW4_CALIB_MAX_TOKENS` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Teto `8192u` de tokens de calibração em `SCARQW4C` |
| `scar_qw4_calib_geom_valid` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++/CUDA | Validador único `(num_layers, d_model, num_experts, num_tokens)` de `SCARQW4C` |
| `ScarQw4CalibHeaderV1` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Cabeçalho binário 64B Law-1 zero-padding de `SCARQW4C` |
| `ScarQw4CalibView` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | View validada `mmap` de `SCARQW4C` |
| `scar_qw4_calib_pack_to_buf` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Empacotador auto-validado 64B-alinhado de `SCARQW4C` |
| `scar_qw4_calib_write_file_atomic` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Escritor atômico Law-10 `O_EXCL` de `.qw4cal` |
| `scar_qw4_calib_view_bind` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Validador Law-1 `sNaN`-safe de `SCARQW4C` |
| `SCAR_QW4_SGM_POST_SCAR_CANCEL_RATIO_F32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Razão `0.00390625f` (`2^-8`) de cancelamento pós-`(scar + spike)` em `scar_core_qw4_sgm_post_scar_fail_f32` |
| `scar_core_qw4_sgm_post_scar_fail_f32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Guarda Law-7 bilinear pós-`(scar + spike)` FTZ-imune combinando Hölder + cancelamento `>= 8` bits contra truncamento FP16 |
| `SCAR_QW4_GEMV_MAX_ROWS_PER_TG` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto `16u` linhas/TG (`4` linhas/SIMDgroup em `work_rows >= 512`) de `k_qw4_block_gemv` |
| `SCAR_QW4_GEMV_HW16_MAX_ROWS_PER_TG` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto `32u` linhas/TG (`8` half-warps × `4` linhas) para os kernels `hw16` `B=1` (`i4`, `i4_scar`, `i4_scar_b4`, `e8h`) |
| `scar_core_qw4_block_gemv_hw16_rows_per_hw` | `native/include/ai/poc/scar_qw4_math.inc` | All | Seletor adaptativo `{1, 2, 4}` linhas/half-warp (`<=256 -> 1`, `<=1024 -> 2`, `>1024 -> 4`) para GEMV `hw16` `B=1` |
| `scar_core_qw4_block_gemv_hw16_rows_per_tg` | `native/include/ai/poc/scar_qw4_math.inc` | All | Largura adaptativa `{8, 16, 32}` linhas/TG (`rows_per_hw << 3`) compartilhada por `scar_qw4_shaders.metal`, `scar_qw4_metal.mm` e `test_metal_phase1.mm` |
| `SCAR_QW4_REPAIR_IND_STRIDE` | `native/include/ai/poc/scar_qw4_math.inc` | All | Stride `16u` bytes por slot `MTLDispatchThreadgroupsIndirectArguments` no fallback frio `B=1` |
| `SCAR_QW4_REPAIR_IND_SLOTS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Capacidade fixa `16u` slots disjuntos de `repair_ind` para ondas concorrentes `B=1` |
| `scar_core_qw4_is_fast_gemv_slot` | `native/include/ai/poc/scar_qw4_math.inc` | All | Predicado fonte-única host+GPU de elegibilidade de slot rápido `B=1` (`FP16_SCALES`, `INT4` sem 2-bit, `E8H`/`JRACE4` sem scar/spike) compartilhado por `scar_qw4_metal_priv.h` e `scar_qw4_shaders.metal` |
| `SCAR_QW4_HC_UP_CHANNELS_PER_TG` | `native/include/ai/poc/scar_qw4_math.inc` | All | Largura `4u` canais `d`/TG (`1` canal `d`/SIMDgroup × `4` SGs) no modo fundido `SCAR_QW4_RAW_ACT_HC4_CONTRACT` |
| `SCAR_QW4_SPEC_EWMA_INIT_Q10` | `native/include/ai/poc/scar_qw4_math.inc` | All | Semente inicial neutra `512u` (`50%` em escala Q10) da EWMA de aceite especulativo em `ScarQw4TokenDrafter` |
| `SCAR_QW4_ENGRAM_IO_PAGE_BYTES` | `native/include/ai/poc/scar_qw4_math.inc` | All | Página física `16384u` (`16 KiB`) de coalescência LBA `F_NOCACHE` no decodificador em lote `ScarEngramReader` |
| `SCAR_QW4_ENGRAM_BATCH_MAX_LOOKUPS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Janela fixa `O(1)` `32768u` (`2048` passos × `16` cabeças) de buscas LBA ordenadas em `ScarEngramRowCache` |
| `scar_core_qw4_block_gemv_rows_per_sg` | `native/include/ai/poc/scar_qw4_math.inc` | All | Seletor adaptativo `{1, 2, 4}` linhas/SG (`work_rows < 64`, `64..511`, `>= 512`) de `k_qw4_block_gemv` (Metal & CUDA) |
| `scar_core_qw4_block_gemv_rows_per_tg` | `native/include/ai/poc/scar_qw4_math.inc` | All | Largura adaptativa `{4, 8, 16}` linhas/TG (divisores exatos de `64`) de `k_qw4_block_gemv` |
| `scar_core_qw4_spec_draft_horizon_ex` | `native/include/ai/poc/scar_qw4_math.inc` | All | Seletor de horizonte especulativo com consenso positivo 2-grama, consciência `MoE-LRU` SSD e throttle EWMA |
| `scar_engram_resolve_step_rows_u64` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++/CUDA | Resolvedor único `O(1)` de índices de linha N-grama por cabeça compartilhado por `step_f32` e `batch_f32` |
| `scar_engram_reader_stage_hdr` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Etapa 1 single-FD anti-TOCTOU de `ScarEngramReader` (abre `fd` regular e valida Law-1 `hdr + meta`) |
| `scar_engram_reader_finalize_open` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++ | Etapa 2 single-FD de `ScarEngramReader` adotando `mmap` ou cache `32 MiB` `F_NOCACHE` conforme orçamento RWSS real |
| `scar_qw4_decode_engram_reader_batch_f32` | `native/include/ai/poc/scar_qw4_containers.h` | C/C++/CUDA | Decodificador em lote `0.0-ULP` `SCARENG1` (paralelo `mmap` ou misses ordenados por LBA e coalescidos em páginas de `16 KiB` `F_NOCACHE`) |
| `SCAR_ENGRAM_FLAG_KNOWN_MASK` | `native/include/ai/poc/scar_qw4_containers.h` | `C11/Metal/CUDA` | Máscara `0x0001u` de flags conhecidas em `ScarEngramHeaderV1` |
| `SCAR_QW4_SPEC_H2_SIZE` | `native/include/ai/poc/scar_qw4_math.inc` | `C11/C++20/CUDA/MSL` | Tabela 2-gram `65536u` em `ScarQw4TokenDrafter` |
| `SCAR_QW4_SPEC_H4_SIZE` | `native/include/ai/poc/scar_qw4_math.inc` | `C11/C++20/CUDA/MSL` | Tabela 4-gram `65536u` em `ScarQw4TokenDrafter` |
| `scar_core_qw4_bank_ctrl_spec_q15_stash` | `native/include/ai/poc/scar_qw4_math.inc` | `C11/C++20/CUDA/MSL` | Extrator bit 26 `SPEC_Q15_STASH` em `k_qw4_scache_mh_recall_chunk` |
| `scar_core_qw4_spec_q15_head_stride` | `native/include/ai/poc/scar_qw4_math.inc` | `C11/C++20/CUDA/MSL` | Stride 64-bit overflow-safe `rl + bmax + SCAR_QW4_SPEC_MAX_DRAFT` do stash Q15 por cabeça KV |
| `scar_core_ple_conv_ring_len` | `native/include/ai/poc/scar_qw4_math.inc` | `C11/C++20/CUDA/MSL` | Comprimento canônico do anel causal PLE Conv1D |
| `SCAR_QW4_FAST_GEMV_I4` | `native/include/ai/poc/scar_qw4_math.inc` | All | Bitmask `0x01u` de especialização `INT4_BLK64` puro (`r==0 && sp==0`) promovido para `scar_qw4_math.inc` |
| `SCAR_QW4_FAST_GEMV_E8H` | `native/include/ai/poc/scar_qw4_math.inc` | All | Bitmask `0x02u` de especialização `E8H_12B`/`E8H_14B_PURE` promovido para `scar_qw4_math.inc` |
| `SCAR_QW4_FAST_GEMV_JRACE4` | `native/include/ai/poc/scar_qw4_math.inc` | All | Bitmask `0x04u` de especialização `JOINT_RACE4_E8` promovido para `scar_qw4_math.inc` |
| `SCAR_QW4_FAST_GEMV_I4_SCAR` | `native/include/ai/poc/scar_qw4_math.inc` | All | Bitmask `0x08u` de especialização `INT4_BLK64 + INT4_SCAR/COL_SPIKE` promovido para `scar_qw4_math.inc` |
| `SCAR_QW4_FAST_GEMV_FALLBACK` | `native/include/ai/poc/scar_qw4_math.inc` | All | Bitmask `0x80u` de fallback universal (`FP32` scales, `2-bit` scar ou codecs legados) promovido para `scar_qw4_math.inc` |
| `SCAR_QW4_SGM_RAW_MIN_BATCH` | `native/include/ai/poc/scar_qw4_math.inc` | All | Limiar `10u` (`> SCAR_QW4_SPEC_MAX_BATCH`) de despacho `k_qw4_raw_f16_gemm_sgm` preservando FP32 exato `0-ULP` em todo `B <= 9` especulativo |
| `SCAR_QW4_SMALL_B_I4_ROWS_PER_TG` | `native/include/ai/poc/scar_qw4_math.inc` | All | Largura canônica `32u` linhas/TG (`4` lanes/linha) de `k_qw4_block_gemm_i4{_scar,}_small_b` (compartilhada por `scar_qw4_metal.mm`, `scar_qw4_shaders.metal` e testes) |
| `SCAR_QW4_SMALL_B_MOE_ROWS_PER_TG` | `native/include/ai/poc/scar_qw4_math.inc` | All | Largura canônica `16u` linhas/TG (`8` lanes/linha) de `k_qw4_block_gemm_{e8h,jrace4}_small_b` (compartilhada por `scar_qw4_metal.mm`, `scar_qw4_shaders.metal` e testes) |
| `scar_core_qw4_use_i4_small_b_gemm` | `native/include/ai/poc/scar_qw4_math.inc` | All | Predicado fonte-única de elegibilidade `INT4_BLK64` (+`INT4_SCAR`) small-B (`2 <= B <= 9`) para `k_qw4_block_gemm_i4{_scar,}_small_b` |
| `scar_core_qw4_use_moe_small_b_grouped` | `native/include/ai/poc/scar_qw4_math.inc` | All | Predicado fonte-única Full-ZC de MoE agrupado deduplicado small-B (`2 <= B <= 32`, `E>=64` em `B>=16`, `E8H`/`JRACE4`, `r=0, sp=0`) |

### Estado 2 — Uso Único em Header/Shader Compartilhado (`<= 1` consumidor ativo)

| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `ScarQw4SubId` | `native/include/ai/poc/scar_qw4_containers.h` | Enum canônico de sub-IDs `SCARQW41` |
| `SCAR_QW4_SGM_RAW_MIN_ROWS` | `native/include/ai/poc/scar_qw4_math.inc` | Piso `8u` linhas para despacho `k_qw4_raw_f16_gemm_sgm`, `1×` em `scar_qw4_metal.mm` |
| `SCAR_QW4_SGM_MAX_EXP_SPAN` | `native/include/ai/poc/scar_qw4_math.inc` | Span máximo `8` de `tile_e` para `k_qw4_block_gemm_i4_sgm`, `1×` em MSL |
| `SCAR_QW4_SGM_F16_SCALE_EXP_MIN` | `native/include/ai/poc/scar_qw4_math.inc` | Piso `1u` `2^-14` de expoente FP16 normal de `block_scale`, `1×` em MSL |
| `SCAR_QW4_SGM_F16_SCALE_EXP_MAX` | `native/include/ai/poc/scar_qw4_math.inc` | Teto `26u` `2^12` anti-overflow de `8*bs` em `half`, `1×` em MSL |
| `SCAR_QW4_SPEC_MAX_HOPS` | `native/include/ai/poc/scar_qw4_math.inc` | Limite `16u` saltos na cadeia 2-gram `O(1)` em `scar_qw4_agent.c` |
| `SCAR_QW4_SPEC_MAX_MATCH_EXT` | `native/include/ai/poc/scar_qw4_math.inc` | Extensão reversa máxima `16u` tokens em `scar_qw4_agent.c` |
| `SCAR_QW4_GEMV_I4_WIDE_MAX_ROWS` | `native/include/ai/poc/scar_qw4_math.inc` | Teto `512u` linhas elegíveis para `k_qw4_block_gemv_i4_wide`, `1×` em `scar_core_qw4_use_i4_wide_gemv` |
| `SCAR_QW4_GEMV_I4_WIDE_MIN_BPR` | `native/include/ai/poc/scar_qw4_math.inc` | Piso `32u` blocos/linha elegíveis para `k_qw4_block_gemv_i4_wide`, `1×` em `scar_core_qw4_use_i4_wide_gemv` |
| `SCAR_QW4_HC_FUSED_PREP_MAX_TILES` | `native/include/ai/poc/scar_qw4_math.inc` | Teto `4u` tiles Block-64 elegíveis para `k_qw4_hc_raw_act_prep_fused`, `1×` em `scar_core_qw4_can_fuse_hc_raw_act_prep` |

### Estado 3 — Dívida DRY Aberta

- **0 itens.**
