# Categoria F2 — Containers Qwen4-SCache (`SCARQW41`/`SCARENG1`/`SCARBPE1`/`SCARQW4S`), `Safetensors`, `ScarJsonCursor` & Camada Agêntica

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `F2`** · **`191` Estado 1 + `18` Estado 2 = `209` símbolos (`0` Estado 3)**

## Categoria F2 — Containers Qwen4-SCache (`SCARQW41`/`SCARENG1`/`SCARBPE1`/`SCARQW4S`), `Safetensors`, `ScarJsonCursor` & Camada Agêntica

### Estado 1 — Canônico Compartilhado (Reuso Obrigatório, Zero Bypass)
| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `SCAR_MOE_MAX_TOPK` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto canônico `8u` de MoE Top-K para PoC externa (`SCAR_MOS_MAX_TOPK = 4u` soberano intocado) |
| `SCAR_QW4_VACUUM_TOKEN_SENTINEL` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Sentinela `0xFFFFFFFFu` de vácuo/abstenção epistêmica em vocabulários `uint32_t` (`V=248320`) |
| `SCAR_QW4_RECENT_RING_CAP` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Capacidade fixa `64u` do anel anti-loop recente de tokens Qw4 (`scar_qw4_engine_cpu.c` + `scar_qw4_metal.mm` + `scar_infer_shaders.metal`) |
| `SCAR_QW4_MIN_RING_LEN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso canônico `4u` da capacidade do `SlidingRing` SCache Qw4 (`scar_qw4_engine.h` + `scar_qw4_infer.c` + testes) |
| `SCAR_QW4_MAX_RING_LEN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto canônico `512u` da capacidade do `SlidingRing` SCache Qw4 (`scar_qw4_engine.h` + `scar_qw4_engine_cpu.c` + `scar_infer_shaders.metal` + `scar_qw4_infer.c`) |
| `SCAR_QW4_MAX_BIORTH_SLOTS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto canônico `256u` da roda dupla biortogonal SCache Qw4 (`scar_qw4_engine.h` + `scar_qw4_engine_cpu.c` + `scar_infer_shaders.metal`) |
| `SCAR_QW4_MAX_HEAD_DIM` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto canônico `1024u` de `head_dim` QSA/SCache GQA (`scar_qw4_engine.h` + `scar_infer_shaders.metal`) |
| `SCAR_QW4_SAMP_NUM_TGS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Grade canônica `64u` TGs para estágios paralelos 1–2 do sampler `Tsallis-1.5` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm` + testes) |
| `SCAR_QW4_SAMP_MAX_CANDS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Capacidade SRAM `1024u` de candidatos filtrados no sampler `Tsallis-1.5` com fallback full-vocab (`scar_infer_shaders.metal` + `scar_qw4_metal.mm` + testes) |
| `SCAR_QW4_PREFILL_MAX_BATCH` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto canônico `128u` de lote de prompt prefill Wave C/B2 (`scar_infer_shaders.metal` + `scar_qw4_metal.mm` + testes) |
| `SCAR_QW4_GEMM_TM` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Largura de micro-tile de tokens `8u` para `k_qw4_block_gemm` + `k_qw4_moe_group_sort` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm` + testes) |
| `SCAR_QW4_RAW_GEMM_TM` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Largura de micro-tile de tokens `8u` para `k_qw4_raw_f16_gemm` Wave B1/B2 (`scar_infer_shaders.metal` + `scar_qw4_metal.mm` + testes) |
| `SCAR_QW4_GEMV_ROWS_PER_TG` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Largura canônica `8u` linhas/TG (`2` linhas/SIMDgroup) para `k_qw4_block_gemv` e `k_qw4_raw_f16_gemv` (Wave B2, MSL + host + testes) |
| `SCAR_QW4_GEMM_ROWS_PER_TG` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Largura canônica `4u` linhas/TG (`1` linha/SIMDgroup) para `k_qw4_block_gemm` e `k_qw4_raw_f16_gemm` (Wave B2, MSL + host + testes) |
| `SCAR_QW4_MOE_MAX_ASSIGN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Capacidade fixa `1024u` (`128 * 8`) de atribuições MoE por lote (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `SCAR_QW4_MOE_SORT_EID_SHIFT` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Deslocamento `10u` (`log2(SCAR_QW4_MOE_MAX_ASSIGN)`) para empacotamento `(eid << 10) \| (b << 3) \| k` em `k_qw4_moe_group_sort` + `static_assert` em `scar_qw4_metal.mm` (Wave B2) |
| `SCAR_QW4_MOE_IND_PREP_GU` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice indireto `0u` de `k_qw4_gemv_prep_tiles` MoE `gate_up` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `SCAR_QW4_MOE_IND_SCAR_GU` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice indireto `1u` de `k_qw4_gemv_prep_scar` MoE `gate_up` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `SCAR_QW4_MOE_IND_GU` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice indireto `2u` de `k_qw4_block_gemm` MoE `gate_up` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `SCAR_QW4_MOE_IND_ACT` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice indireto `3u` de `k_qw4_elem_op` porta $C^1$ MoE (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `SCAR_QW4_MOE_IND_PREP_DN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice indireto `4u` de `k_qw4_gemv_prep_tiles` MoE `down` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `SCAR_QW4_MOE_IND_SCAR_DN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice indireto `5u` de `k_qw4_gemv_prep_scar` MoE `down` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `SCAR_QW4_MOE_IND_DN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice indireto `6u` de `k_qw4_block_gemm` MoE `down` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `scar_core_qw4_gemv_tile_w` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Largura canônica de tile Block-GEMV (`64` ou `fwht_width` em `FWHT_WIDE`, `scar_qw4_engine_cpu.c` + `scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `scar_qw4_validate_moe_slab` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Validador Law-1 de `LayerMoESlab` contíguo (`< 2 GiB`, spans disjuntos, sem `(expert_id, proj_kind)` duplicado) |
| `scar_qw4_view_bind` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Binder fail-closed Law-1 + dual CRC32 + alinhamento 16 KiB do container `SCARQW41` |
| `scar_qw4_view_find_tensor` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Busca alignment-safe por `tensor_id` em `ScarQw4View` |
| `scar_qw4_writer_begin` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Abertura atômica (`scar_open_unique_tmp_fd`, `O_EXCL`/`O_NOFOLLOW`) do escritor streaming `SCARQW41` |
| `scar_qw4_writer_append_tensor` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Append 64B-alinhado com CRC32 incremental e validação `LayerMoESlab` no escritor `SCARQW41` |
| `scar_qw4_writer_commit` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Selagem 16 KiB + `hdr_crc32` + `fsync` + `rename` atômico do escritor `SCARQW41` |
| `scar_engram_view_bind` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Binder fail-closed 64-bit Law-1 do container `SCARENG1` (`E8` `20 B/row` / `E8-MS` `24 B/row`, zero `% 0`) |
| `scar_engram_encode_row_f32` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Codificador Block-64 `E8`/`E8-MS` + `signs64` + escala `FP16` de linha `SCARENG1` |
| `scar_engram_decode_row_o1_f32` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Decodificador O(1) alignment-safe Law-8 (`scar_ld_u16`, `FWHT-64` normalizado + `signs64`) de `SCARENG1` |
| `scar_engram_pack_to_buf` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Empacotador fail-closed com dual CRC32 e auto-validação do container `SCARENG1` |
| `scar_bpe_pack_to_buf` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Empacotador 64B-alinhado `uint32_t` com dual CRC32 do container `SCARBPE1` |
| `scar_bpe_view_bind` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Binder Law-1 de `SCARBPE1` (offsets não-decrescentes com suporte a lacunas finais, rejeita tokens vazios em merges, self-loop e pares duplicados) |
| `scar_bpe_decode_tokens` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Decodificador overflow-safe `uint32_t[] -> bytes` sobre `ScarBpeView` |
| `scar_bpe_encode_bytes` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Codificador determinístico `bytes -> uint32_t[]` com tabela hash de merges sobre `ScarBpeView` |
| `scar_safetensors_bind` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Parser puro C11 RFC-8259 (profundidade `<= 32`, `<= 64 MiB`) + Law-1 disjunção de `safetensors` |
| `scar_safetensors_open_mmap` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Abertura `mmap` segura (`scar_mmap_open`) + bind de arquivo `.safetensors` |
| `scar_safetensors_close` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Liberação segura de `ScarSafetensorsView` (`tensors` + `munmap`) |
| `scar_safetensors_find` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Busca exata por nome de tensor em `ScarSafetensorsView` |
| `scar_safetensors_read_f32` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Leitor Law-8 alignment-safe para `BF16`/`F16`/`F32`/`F64`/`F8_E4M3`/`F8_E5M2`/`I64`..`BOOL` |
| `scar_qw4_writer_abort` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Limpeza segura + `unlink` de tmp em falha do escritor `SCARQW41` (`scar_qw4_containers.c` + `scar-qw4-convert`) |
| `scar_bpe_token_bytes` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Consulta O(1) de bytes por `token_id` em `ScarBpeView` (`scar_qw4_containers.c` + `scar-qw4-convert` + testes) |
| `scar_safetensors_dtype_bytes` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Largura em bytes dos dtypes `safetensors` (`scar_safetensors.c` + testes) |
| `scar_qw4_make_tensor_id` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Mapeamento bijetivo não-nulo `(layer_idx, sub_id) -> uint32_t tensor_id` |
| `scar_qw4_sub_allows_raw_f16_mat` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Allowlist canônica fail-closed dos 4 `sub_id` (`DN_IN_{A,B}`, `QSA_{K,V}_PROJ`) elegíveis a `RAW_FP16` dual (`scar-qw4-convert` + C99 + Metal + testes) |
| `ScarMoeSlabEntryInput` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Entrada de blob `SC2DSCAR v2` para empacotamento em `LayerMoESlab` contíguo |
| `scar_qw4_pack_moe_slab_to_buf` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Empacotador `< 2 GiB` 64B-alinhado + auto-validador de `LayerMoESlab` (`scar_qw4_containers.c` + `scar-qw4-convert` + testes) |
| `ScarEngramStreamWriter` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Escritor streaming atômico 64-bit `SCARENG1` (`O_EXCL`/`O_NOFOLLOW` + CRC32 incremental + `fsync` + `rename`) |
| `scar_engram_writer_begin` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Inicialização atômica do escritor streaming `SCARENG1` (metadados 64B-alinhados + `lstat` anti-symlink) |
| `scar_engram_writer_append_rows_f32` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Append paralelo (`scar_parallel_chunks_run`) em blocos de 1024 linhas `E8`/`E8-MS` + CRC32 incremental |
| `scar_engram_writer_commit` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Selagem fail-closed (`rows_written == num_entries`, pad 64B, dual CRC32, `lseek(0)`, `fsync`, `rename`) |
| `scar_engram_writer_abort` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Limpeza segura + `unlink` de tmp em falha do escritor streaming `SCARENG1` |
| `scar_bpe_convert_hf_tokenizer_json` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Conversor offline `tokenizer.json -> SCARBPE1` (GPT-2 inverse `U+0100->0x00`, `added_tokens` raw UTF-8, `["a","b"]` & `"a b"`, lacunas) |
| `scar_safetensors_read_slice_f32` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Leitor alignment-safe de fatia arbitrária `[elem_offset .. +elem_count)` em `ScarSafetensorsView` (`scar_safetensors.c` + `scar-qw4-convert` + testes) |
| `scar_safetensors_read_i64` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Leitor exato 64-bit `I64` (`> 2^24` sem perda FP32, `scar_ld_le_i64`, fail-closed fora de `SCAR_ST_DT_I64`) |
| `ScarJsonCursor` | `native/include/scar_codec_internal.h` | C11 / C++20 | Cursor do micro-lexer RFC-8259 compartilhado por `safetensors`, `tokenizer.json`, `scar-qw4-convert` e `scar_qw4_agent.c` |
| `scar_json_skip_ws` | `native/include/scar_codec_internal.h` | C11 / C++20 | Avanço de espaços RFC-8259 sobre `ScarJsonCursor` |
| `scar_json_parse_string` | `native/include/scar_codec_internal.h` | C11 / C++20 | Parser de string JSON com decodificação UTF-8/surrogates e modo NUL-safe (`allow_nul`) |
| `scar_json_parse_u64` | `native/include/scar_codec_internal.h` | C11 / C++20 | Parser overflow-safe de inteiro JSON `uint64_t` |
| `scar_json_parse_f64` | `native/include/scar_codec_internal.h` | C11 / C++20 | Parser finito RFC-8259 `double` sobre `ScarJsonCursor` (`scar_safetensors.c` + `scar_qw4_agent.c`) |
| `scar_json_parse_bool` | `native/include/scar_codec_internal.h` | C11 / C++20 | Parser de booleano JSON (`true`/`false`) |
| `scar_json_parse_null` | `native/include/scar_codec_internal.h` | C11 / C++20 | Parser de literal JSON `null` sobre `ScarJsonCursor` (`scar_safetensors.c` + `scar_qw4_agent.c`) |
| `scar_json_skip_value` | `native/include/scar_codec_internal.h` | C11 / C++20 | Skipper recursivo com limite de profundidade `<= 32` sobre `ScarJsonCursor` |
| `scar_json_escape_bytes` | `native/include/scar_codec_internal.h` | C11 / C++20 | Escapador RFC-8259 de bytes UTF-8 para interior de string JSON (`scar_safetensors.c` + `scar_qw4_agent.c` + `scar_qw4_serve.c`) |
| `scar_hash_bytes_fnv1a64` | `native/include/scar_codec_internal.h` | C11 / C++20 | Hash FNV-1a 64-bit + `scar_core_splitmix64` compartilhado por `SCARBPE1`, `SCARQW4S`, `ScarQw4PrefixCache` e `scar-qw4-convert` |
| `scar_core_engram_ngram_hash_u64` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Hash determinístico 64-bit de N-grama PLE/Engram (`scar_qw4_engine_cpu.c` + `scar_qw4_metal.mm` + `test_c99_phase0.c`) |
| `scar_qw4_view_get_desc` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Leitor indexado alignment-safe de descritor `SCARQW41` (`scar_qw4_engine_cpu.c` + `scar_qw4_metal.mm` + `test_c99_phase0.c`) |
| `SCAR_QW4_FAST_PDOT_MIN_BITS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso `0x33800000u` (`2^-24`) Law-7 anti-FTZ compartilhado por `msl_qw4_block_accum_hybrid` (`scar_infer_shaders.metal`) e `scar_core_qw4_biorth_dd_is_normal_f32` (`scar_math_2e_core.inc`) |
| `ScarQw4StateHeaderV1` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Cabeçalho binário 128B Law-1 `SCARQW4S` de snapshot $\mathcal{O}(1)$ cross-backend C99 $\leftrightarrow$ Metal |
| `SCAR_QW4_STATE_MAX_STEP_IDX` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Teto causal fixo v1 `UINT32_MAX - 32ULL` de `step_idx` impedindo wraparound uint32 em snapshots `SCARQW4S` sem quebrar ABI v1 (`scar_qw4_containers.c` + C99 + Metal + Gate 30) |
| `ScarQw4StateLayerDescV1` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Descritor binário 128B por camada do container `SCARQW4S` (DeltaNet + SCache + PLE) |
| `scar_qw4_state_validate_buf` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Validador standalone Law-1 + causal `step_idx` + finitude de buffer `SCARQW4S` |
| `ScarQw4StateLayerBind` | `native/include/scar_codec_internal.h` | C11 / C++20 | Adapter interno de ponteiros por camada compartilhado por C99 e Metal para pack/unpack `SCARQW4S` |
| `ScarQw4StateEngineBind` | `native/include/scar_codec_internal.h` | C11 / C++20 | Adapter interno de estado global compartilhado por C99 (`dn_state_transposed=1`) e Metal (`0`) |
| `scar_qw4_state_calc_total_bytes` | `native/include/scar_codec_internal.h` | C11 / C++20 | Calculadora 64B-alinhada overflow-safe do tamanho exato de snapshot `SCARQW4S` (`scar_qw4_containers.c` + C99 + Metal) |
| `scar_qw4_state_pack_mem` | `native/include/scar_codec_internal.h` | C11 / C++20 | Serializador único `SCARQW4S` com transposição `[nv,vd,kd]->[nv,kd,vd]` e auto-validação (C99 + Metal) |
| `scar_qw4_state_unpack_mem` | `native/include/scar_codec_internal.h` | C11 / C++20 | Desserializador único transacional 2-fases fail-closed `SCARQW4S` (C99 + Metal) |
| `scar_qw4_state_save_file_bind` | `native/include/scar_codec_internal.h` | C11 / C++20 | Escritor atômico (`scar_write_buffer_atomic`, zero `O_TRUNC`) de arquivo `.qw4state` (C99 + Metal) |
| `scar_qw4_state_load_file_bind` | `native/include/scar_codec_internal.h` | C11 / C++20 | Leitor `O_NOFOLLOW` + `S_ISREG` + `read()` exato (zero `SIGBUS`) de arquivo `.qw4state` (C99 + Metal) |
| `ScarQw4EngineConfig` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Configuração pública unificada dos motores Qwen4-SCache C99 e Apple Metal Zero-Copy |
| `ScarQw4ModelInfo` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Metadados públicos de topologia (DeltaNet, SCache MH, MoE, HC, PLE, `.uscar v2`) dos motores Qwen4-SCache |
| `ScarQw4StepMetrics` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Telemetria pública por token (`chosen_token`, `is_vacuum`, `uscar_hits`, `delta_bytes == 0`, `uint64_t step_idx`) |
| `scar_qw4_default_engine_config` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Inicializador canônico de `ScarQw4EngineConfig` (`scar_qw4_engine_cpu.c` + `scar_qw4_metal.mm` + `scar_qw4_infer.c` + testes) |
| `scar_qw4_validate_readout_params` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Validador fail-closed único de `(inv_temp > 0, vacuum_kappa, anti_loop_pen)` compartilhado por config & setter dinâmico (C99 + Metal) |
| `scar_qw4_validate_engine_config` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Validador fail-closed único de `ScarQw4EngineConfig` (`scar_qw4_engine_cpu.c` + `scar_qw4_metal.mm`) |
| `scar_qw4_validate_deltanet_geom` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Validador único de geometria GQA DeltaNet (`kd == vd`, `nv % nk == 0`, C99 + Metal Marco 3) |
| `scar_qw4_validate_final_hc` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Validador fail-closed único de `hyper_connection_mixer` raiz (`FINAL_HC`) vs `final_norm` (`scar_qw4_engine_cpu.c` + `scar_qw4_metal.mm` + testes) |
| `scar_qw4_decode_engram_step_f32` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Decodificador O(1) de passo `SCARENG1` (`ple_tok_hist -> e_cat`, `scar_qw4_engine_cpu.c` + `scar_qw4_metal.mm`) |
| `scar_qw4_cpu_block_gemv_f32` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Block-GEMV ortogonal-adjunto de referência C99 sobre `SC2DSCAR v2` estendido |
| `scar_qw4_cpu_open` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Abertura fail-closed do motor C99 Qwen4-SCache (`scar_qw4_engine_cpu.c` + `scar_qw4_infer.c` + testes) |
| `SCAR_QW4_STEP_SKIP_READOUT` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Flag `0x0001u` para pular `lm_head` + sampler em tokens intermediários de prefill preservando estado $\mathcal{O}(1)$ idêntico |
| `scar_qw4_validate_step_flags` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Validador fail-closed único de `step_flags` + `out_logits_opt` compartilhado por C99 e Metal |
| `scar_qw4_validate_prefill_args` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Pré-validador atômico fail-closed de `token_ids[0..count-1] < vocab_size` + `step_flags` compartilhado por C99 e Metal antes de qualquer mutação |
| `scar_qw4_cpu_step_token_ex` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Passo $\mathcal{O}(1)$ C99 com flags (`SCAR_QW4_STEP_SKIP_READOUT`, `scar_qw4_engine_cpu.c` + `scar_qw4_infer.c` + testes) |
| `scar_qw4_cpu_prefill_tokens` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Prefill em lote C99 atômico (`scar_qw4_engine_cpu.c` + `scar_qw4_infer.c` + testes) |
| `scar_qw4_cpu_step_token` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Passo $\mathcal{O}(1)$ por token do motor C99 Qwen4-SCache (`scar_qw4_engine_cpu.c` + `scar_qw4_infer.c` + testes) |
| `scar_qw4_cpu_close` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Encerramento seguro do motor C99 Qwen4-SCache |
| `scar_qw4_cpu_clear_recent_tokens` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Limpeza O(1) exclusiva do anel anti-loop recente C99 (preserva SCache/DeltaNet/PLE/step_idx; `scar_qw4_engine_cpu.c` + `scar_qw4_infer.c` + Gate 29) |
| `scar_qw4_cpu_state_snapshot_bytes` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Consulta de tamanho exato 64B-alinhado de snapshot `SCARQW4S` C99 (`scar_qw4_engine_cpu.c` + `scar_qw4_agent.c` + testes) |
| `scar_qw4_cpu_save_state_mem` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Serialização $\mathcal{O}(1)$ em RAM de estado C99 (`scar_qw4_engine_cpu.c` + `scar_qw4_agent.c` + testes) |
| `scar_qw4_cpu_load_state_mem` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Restauração transacional $\mathcal{O}(1)$ de snapshot `SCARQW4S` em C99 (`scar_qw4_engine_cpu.c` + `scar_qw4_agent.c` + testes) |
| `scar_qw4_cpu_save_state_file` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Exportação atômica em disco `.qw4state` C99 (`scar_qw4_engine_cpu.c` + `scar_qw4_agent.c` + Gate 30) |
| `scar_qw4_cpu_load_state_file` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Carga segura (`O_NOFOLLOW`) de arquivo `.qw4state` C99 (`scar_qw4_engine_cpu.c` + `scar_qw4_agent.c` + Gate 30) |
| `scar_qw4_metal_open` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Abertura multi-window Zero-Copy do motor Apple Metal Qwen4-SCache (`scar_qw4_metal.mm` + `scar_qw4_infer.c` + Gate 27) |
| `scar_qw4_metal_step_token_ex` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Passo $\mathcal{O}(1)$ Metal com flags (`SCAR_QW4_STEP_SKIP_READOUT`, `scar_qw4_metal.mm` + `scar_qw4_infer.c` + Gate 27) |
| `scar_qw4_metal_prefill_tokens` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Prefill em lote Metal Wave C/B2 (`B <= 128`, weight-reuse GEMM + Zero-Sync indirect MoE + overlap Hit-Wave/Miss-Wave 1 LRU, `scar_qw4_metal.mm` + `scar_qw4_infer.c` + Gate 27) |
| `scar_qw4_metal_step_token` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Passo Zero-Sync (1 `MTLCommandBuffer`/token) do motor Metal Qwen4-SCache |
| `scar_qw4_metal_close` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Encerramento Law-10 ARC do motor Metal Qwen4-SCache |
| `scar_qw4_metal_clear_recent_tokens` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Limpeza O(1) exclusiva do anel anti-loop recente Metal (preserva SCache/DeltaNet/PLE/step_idx; `scar_qw4_metal.mm` + `scar_qw4_infer.c` + Gate 27) |
| `scar_qw4_metal_state_snapshot_bytes` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Consulta de tamanho exato 64B-alinhado de snapshot `SCARQW4S` Metal (`scar_qw4_metal.mm` + `scar_qw4_agent.h` + Gate 27l) |
| `scar_qw4_metal_save_state_mem` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Serialização $\mathcal{O}(1)$ em RAM de estado Metal (`@autoreleasepool` + guarda `state_poisoned`; `scar_qw4_metal.mm` + `scar_qw4_agent.h` + Gate 27l) |
| `scar_qw4_metal_load_state_mem` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Restauração transacional $\mathcal{O}(1)$ em Metal (cross-backend C99 $\leftrightarrow$ Metal; `scar_qw4_metal.mm` + `scar_qw4_agent.h` + Gate 27l) |
| `ScarQw4MetalLruStats` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Telemetria transparente de Modo Budgeted MoE Expert LRU (`enabled`, `wired_zc_bytes`, `pool_bytes`, `pool_slots`, `hits/misses/evictions`) |
| `scar_qw4_metal_get_lru_stats` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Consulta de estatísticas do Budgeted MoE Expert LRU Metal (`scar_qw4_metal.mm` + `scar_qw4_infer.c` + Gate 27) |
| `scar_qw4_metal_block_gemv_f32` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Block-GEMV Metal standalone sobre `SC2DSCAR v2` estendido (`scar_qw4_metal.mm` + Gate 27) |
| `ScarQw4BackendOps` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Vtable backend-agnóstica C99/Metal para ferramentas, servidor HTTP e benchmarks agênticos |
| `scar_qw4_backend_init_cpu` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Inicializador de `ScarQw4BackendOps` sobre `ScarQw4CpuEngine` (`scar_qw4_agent.c` + `scar_qw4_tool_common.h` + Gate 30) |
| `scar_qw4_backend_init_metal` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Inicializador inline de `ScarQw4BackendOps` sobre `ScarQw4MetalEngine` (`scar_qw4_tool_common.h` + Gate 27l) |
| `ScarQw4PrefixCache` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Cache LRU em RAM de snapshots `SCARQW4S` com teto duplo (`max_entries` + `max_total_bytes`) e epoch GDPR |
| `scar_qw4_prefix_cache_create` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Criador fail-closed de `ScarQw4PrefixCache` (`scar_qw4_agent.c` + `scar_qw4_serve.c` + testes) |
| `scar_qw4_prefix_cache_destroy` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Destruidor sem vazamentos de `ScarQw4PrefixCache` (`scar_qw4_agent.c` + `scar_qw4_serve.c` + testes) |
| `scar_qw4_prefix_cache_find_longest` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Busca de maior prefixo estrito `m < n` com `memcmp` exato (`scar_qw4_agent.c` + Gate 30) |
| `scar_qw4_cached_prefill` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Pipeline único de prefill com restauração de prefixo `SCARQW4S` + anti-loop só-geração (`scar_qw4_agent.c` + `scar_qw4_serve.c` + testes) |
| `scar_qw4_is_stop_token` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Predicado único de token de parada (`eos_id`, `<\|im_end\|>`, `<\|endoftext\|>`, sempre após `is_vacuum`) compartilhado por `infer` e `serve` |
| `scar_qw4_chat_request_free` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Liberação segura de `ScarQw4ChatRequest` (`scar_qw4_agent.c` + `scar_qw4_serve.c` + Gate 30) |
| `scar_qw4_parsed_output_free` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Liberação segura de `ScarQw4ParsedOutput` (`scar_qw4_agent.c` + `scar_qw4_serve.c` + Gate 30) |
| `scar_qw4_parse_chat_request_json` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Parser OpenAI `/v1/chat/completions` sobre `ScarJsonCursor` rejeitando `n != 1` e `logprobs: true` (`scar_qw4_agent.c` + `scar_qw4_serve.c` + Gate 30) |
| `scar_qw4_format_chat_prompt` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Formatador Qwen4 ChatML + `<tools>` + `<tool_response>` com fronteira `sys_prefix_bytes` (`scar_qw4_agent.c` + `scar_qw4_serve.c` + Gate 30) |
| `scar_qw4_parse_assistant_output_ex` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Extrator estruturado schema-aware de `<think>` + `<tool_call>` (Hermes JSON & Qwen4 XML `<function=...><parameter=...>`) (`scar_qw4_agent.c` + `scar_qw4_serve.c` + Gate 30) |
| `scar_qw4_parse_assistant_output` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Wrapper de conveniência (`tools_raw_json_opt = NULL`) sobre `scar_qw4_parse_assistant_output_ex` (`scar_qw4_agent.c` + Gate 30) |
| `scar_qw4_stream_decoder_init` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Inicializador do decodificador incremental UTF-8 4-bytes + holdback de tags SSE (`scar_qw4_agent.c` + `scar_qw4_serve.c` + Gate 30) |
| `scar_qw4_stream_decoder_feed` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Alimentador incremental UTF-8/tags SSE (`scar_qw4_agent.c` + `scar_qw4_serve.c` + Gate 30) |
| `scar_qw4_stream_decoder_finish` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Flush final com `U+FFFD` para UTF-8 truncado em EOS (`scar_qw4_agent.c` + `scar_qw4_serve.c` + Gate 30) |
| `scar_qw4_build_chat_response_json` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Serializador JSON non-stream NUL-safe com telemetria $\mathcal{O}(1)$ (`scar_qw4_agent.c` + `scar_qw4_serve.c` + Gate 30) |
| `scar_qw4_map_temp_to_tsallis_inv_temp` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Mapeamento soberano `temperature >= 0 -> inv_temp > 0` finito `Tsallis-1.5` (zero `argmax`; `scar_qw4_agent.c` + `scar_qw4_serve.c` + `scar_qw4_tool_common.h` + Gate 30) |
| `scar_qw4_tool_opts_init` | `native/tools/scar_qw4_tool_common.h` | C11 / C++20 | Inicializador comum de `ScarQw4ToolOpts` compartilhado por `scar-qw4-infer` e `scar-qw4-serve` |
| `scar_qw4_tool_parse_common_opt` | `native/tools/scar_qw4_tool_common.h` | C11 / C++20 | Parser CLI comum Law-10 (`--model/--engram/--bpe/--uscar/--load-state/--save-state/--ring-len/--temp/...`) compartilhado por `scar-qw4-infer` e `scar-qw4-serve` |
| `scar_qw4_tool_open_engine` | `native/tools/scar_qw4_tool_common.h` | C11 / C++20 | Abertura backend-agnóstica (Metal/C99 + vtable `ScarQw4BackendOps` + `--load-state`) compartilhada por `scar-qw4-infer` e `scar-qw4-serve` |
| `scar_qw4_tool_close_engine` | `native/tools/scar_qw4_tool_common.h` | C11 / C++20 | Fechamento seguro de `ScarQw4ToolEngine` compartilhado por `scar-qw4-infer` e `scar-qw4-serve` |
| `scar_qw4_tool_build_mini_fixture` | `native/tools/scar_qw4_tool_common.h` | C11 / C++20 | Construtor único de fixture sintético `SCARQW41` + `SCARBPE1` + `.uscar v2` compartilhado por `scar-qw4-infer` e `scar-qw4-serve` |
| `scar_test_qw4_reseal_state_crcs` | `native/tests/scar_qw4_test_fixture.h` | C11 / C++20 | Helper único de resselagem dual CRC32 `SCARQW4S` compartilhado por Gate 30 (C99) e Gate 27l (Metal) |
| `scar_qw4_state_compute_geom_hash` | `native/include/scar_codec_internal.h` | C11 / C++20 | Fingerprint FNV1a-64 de pesos + geometria + dinâmica + `uscar_fingerprint` (`scar_qw4_containers.c` + C99 + Metal) |
| `ScarQw4DiskPrefixHeaderV1` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Cabeçalho binário 64B Law-1 `SCARQW4P v1` de prefixo persistente em disco com `tokens_crc32`, `model_geom_hash` e `uscar_fingerprint` |
| `scar_qw4_disk_prefix_calc_total_bytes` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Calculadora 64B-alinhada overflow-safe do tamanho total `SCARQW4P v1` (`scar_qw4_containers.c` + `scar_qw4_agent.c` + Gate 30) |
| `scar_qw4_disk_prefix_pack_buf` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Empacotador auto-validado `SCARQW4P v1` (`tokens` + pad 64B + `SCARQW4S` + dual CRC32; `scar_qw4_containers.c` + `scar_qw4_agent.c` + Gate 30) |
| `scar_qw4_disk_prefix_validate_header` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Validador Law-1 de cabeçalho 64B `SCARQW4P v1` + disjunção de 3 spans (`scar_qw4_containers.c` + `scar_qw4_agent.c` + Gate 30) |
| `scar_qw4_disk_prefix_validate_buf` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Validador completo Law-1 + CRC32 + coerência `step_idx == n_tokens` de buffer `SCARQW4P v1` (`scar_qw4_containers.c` + `scar_qw4_agent.c` + Gate 30) |
| `scar_qw4_cpu_state_geom_hash` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Consulta ao vivo do `model_geom_hash` (incl. `.uscar v2`) no motor C99 (`scar_qw4_engine_cpu.c` + `scar_qw4_agent.c` + Gate 30 + Gate 27l) |
| `scar_qw4_cpu_uscar_fingerprint` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Consulta ao vivo do fingerprint 64-bit `.uscar v2` no motor C99 (`scar_qw4_engine_cpu.c` + `scar_qw4_agent.c` + Gate 30 + Gate 27l) |
| `scar_qw4_metal_state_geom_hash` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Consulta ao vivo do `model_geom_hash` (incl. `.uscar v2`) no motor Metal (`scar_qw4_metal.mm` + `scar_qw4_agent.h` + Gate 27l) |
| `scar_qw4_metal_uscar_fingerprint` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Consulta ao vivo do fingerprint 64-bit `.uscar v2` no motor Metal (`scar_qw4_metal.mm` + `scar_qw4_agent.h` + Gate 27l) |
| `SCAR_QW4_DISK_PREFIX_CACHE_MAX_ENTRIES` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Teto canônico `64u` de entradas persistentes `SCARQW4P v1` em `--state-dir` (`scar_qw4_agent.h` + `.c` + `scar_qw4_serve.c`) |
| `scar_qw4_prefix_cache_attach_disk_dir` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Anexação `dir_fd` `O_DIRECTORY|O_NOFOLLOW` + scan leve + auto-unlink GDPR de `--state-dir` (`scar_qw4_agent.c` + `scar_qw4_serve.c` + Gate 30) |
| `scar_qw4_prefix_cache_purge` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Purga completa com zeroização RAM + `unlinkat()` de `.qw4pfx` em disco + atualização de `uscar_fingerprint` (`scar_qw4_agent.c` + `scar_qw4_serve.c` + Gate 30) |
| `scar_qw4_prefix_cache_get_stats` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Consulta de estatísticas híbridas RAM + disco de `ScarQw4PrefixCache` (`scar_qw4_agent.c` + `scar_qw4_serve.c` + Gate 30) |
| `ScarQw4ToolChoiceMode` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Enum canônico de modo `tool_choice` (`AUTO`/`NONE`/`REQUIRED`/`NAMED`, zero logit masking; `scar_qw4_agent.h` + `.c`) |
| `scar_qw4_parse_uscar_wipe_request_json` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Parser estrito allowlist de `POST /v1/scar/uscar/wipe` (`0xHEX` ou `u64 > 0`; `scar_qw4_agent.c` + `scar_qw4_serve.c` + Gate 30) |
| `scar_qw4_parse_assistant_output_opts` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Parser de saída assistente com controle `allow_tool_calls` para `tool_choice: "none"` (`scar_qw4_agent.c` + `scar_qw4_serve.c` + Gate 30) |
| `scar_qw4_stream_decoder_init_ex` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Inicializador SSE com `ignore_tool_calls` para paridade com `tool_choice: "none"` (`scar_qw4_agent.c` + `scar_qw4_serve.c` + Gate 30) |
| `ScarQw4UsageMetrics` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Struct de telemetria unificada `/v1/chat/completions` incl. `uscar_hits` (`scar_qw4_agent.h` + `.c` + `scar_qw4_serve.c` + Gate 30) |
| `scar_qw4_build_chat_response_json_ex` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Serializador JSON OpenAI com `ScarQw4UsageMetrics` + `uscar_hits` (`scar_qw4_agent.c` + `scar_qw4_serve.c` + Gate 30) |
| `scar_qw4_format_chat_prompt_ex` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Formatador ChatML Qwen4 estendido expondo `out_sys_prefix_bytes_opt` + `out_turn_prefix_bytes_opt` e alinhamento `<think>\n\n</think>\n\n` (`scar_qw4_agent.c` + `scar_qw4_serve.c` + Gate 30, Wave B3) |
| `scar_qw4_resolve_prefix_token_len` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Resolvedor $\mathcal{O}(n)$ sem reconstrução de HT BPE com verificação de barreira especial + fallback exato `memcmp` (`scar_qw4_agent.c` + `scar_qw4_serve.c` + Gate 30, Wave B3) |
| `scar_qw4_cached_prefill_ex` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Prefill cacheado com checkpoint BPE-invariante `save_prefix_len_opt` e tag `is_root` em `sys_prefix` (`scar_qw4_agent.c` + `scar_qw4_serve.c` + Gate 30, Wave B3) |
| `scar_qw4_cache_capture_post_turn` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Captura pós-geração fechada de turno (`[gen_tail, <|im_end|>\n]`, `0.0-ULP`) pós-flush HTTP/SSE (`scar_qw4_agent.c` + Gate 30, Wave B3) |
| `SCAR_QW4_STEP_MUTE_USCAR` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Flag `0x0002u` que silencia `.uscar v2` durante captura Online RRR (C99 + Metal + testes, Wave D1) |
| `SCAR_QW4_AGENT_MAX_STRBUF` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Teto `16 MiB` de buffer de string ChatML/SSE (`scar_qw4_agent.c` + `scar_qw4_serve.c`, Wave 1A) |
| `SCAR_QW4_POST_TURN_RECONCILE_MAX_TOKENS` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Teto `2048u` de reconciliação pós-turno Regime B (`scar_qw4_agent.c` + testes, Wave 1A) |
| `scar_qw4_cache_capture_post_turn_ex` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Captura exata Regime A/B (`0.0-ULP` + `tool_calls` + `enable_thinking` + sem poluir hits; `scar_qw4_agent.c` + `serve` + Gate 30, Wave 1A) |
| `ScarQw4UscarRememberRequest` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Struct de `POST /v1/scar/uscar/remember` (`scar_qw4_agent.c` + `serve` + Gate 30, Wave D1) |
| `scar_qw4_uscar_remember_request_free` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Liberação com zeroização segura de `ScarQw4UscarRememberRequest` (`scar_qw4_agent.c` + `serve` + Gate 30, Wave D1) |
| `scar_qw4_parse_uscar_remember_request_json` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Parser estrito allowlist de `/v1/scar/uscar/remember` rejeitando namespace auto-RRR (`scar_qw4_agent.c` + `serve` + Gate 30, Wave D1) |
| `SCAR_QW4_USCAR_REMEMBER_MAX_BODY_BYTES` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Teto `65536u` de corpo JSON `/v1/scar/uscar/remember` (`scar_qw4_agent.c` + `serve`, Wave D1) |
| `SCAR_QW4_ADMIN_SMALL_MAX_BODY_BYTES` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Teto `4096u` de corpo JSON admin wipe/cache-clear (`scar_qw4_agent.c` + `serve`, Wave D1) |
| `scar_qw4_build_sse_chunk_json` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Serializador de chunk SSE OpenAI (`scar_qw4_agent.c` + `scar_qw4_serve.c` + Gate 30, Wave A1/2A) |
| `scar_qw4_build_sse_usage_chunk_json` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Serializador de chunk final SSE `stream_options.include_usage` (`"choices":[]` + `ScarQw4UsageMetrics`; `scar_qw4_agent.c` + `serve` + Gate 30, Wave 2A) |
| `SCAR_QW4_HC4_MEAN_SCALE_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Fator `0.25f` de média de 4 streams HC (`C99` + `MSL` + `CUDA`, Step 2B) |
| `scar_qw4_validate_raw_tensor_bytes` | `native/include/scar_qw4_containers.h` | C11 / C++20 / CUDA | Validador fail-closed de tensores brutos FP32/FP16/I64 (`C99` + `Metal` + `CUDA`, Step 2B) |
| `scar_qw4_validate_uscar_remember_args` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Validador fail-closed de `uscar_remember_tokens` (`C99` + `Metal` + `CUDA`, Step 2B) |
| `ScarQw4ScacheLayerSizes` | `native/include/scar_qw4_internal.h` | C11 / C++20 / CUDA | Tamanhos overflow-safe de buffers O(1) `SCache MH` (`C99` + `Metal` + `CUDA`, Step 2B) |
| `scar_qw4_calc_scache_layer_sizes` | `native/include/scar_qw4_internal.h` | C11 / C++20 / CUDA | Calculador único de buffers O(1) `SCache MH` (`C99` + `Metal` + `CUDA`, Step 2B) |
| `scar_qw4_state_bind_init_common` | `native/include/scar_qw4_internal.h` | C11 / C++20 / CUDA | Inicializador único de `ScarQw4StateEngineBind` (`C99` + `Metal` + `CUDA`, Step 2B) |
| `SCAR_QW4_SAMP_FILTER_MARGIN_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Margem `2.0001f` do filtro exato `Tsallis-1.5` (`MSL` + `CUDA`, Step 2B) |
| `SCAR_QW4_FAST_TILE_E_SPAN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Amplitude binária `64` em `2^E` do fast-path GEMV (`MSL` + `CUDA`, Step 2B) |
| `SCAR_QW4_FAST_BS_MIN_BITS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso `0x38800000u` (`2^-14`) de escala FP16 normal (`MSL` + `CUDA`, Step 2B) |
| `SCAR_QW4_FAST_PDOT_MAX_BITS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `0x67800000u` (`2^+80`) anti-overflow `FWHT_WIDE` (`MSL` + `CUDA`, Step 2B) |
| `SCAR_QW4_RAW_FAST_ABS_LO_BITS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso `0x2B800000u` (`2^-40`) fast-path FP16 (`MSL` + `CUDA`, Step 2B) |
| `SCAR_QW4_RAW_FAST_ABS_HI_BITS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `0x53800000u` (`2^+40`) fast-path FP16 (`MSL` + `CUDA`, Step 2B) |

### Estado 2 — Uso Único (`<= 1` uso direto ou `1` TU local, Alvo de Promoção Definido)
| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `ScarQw4SubId` | `native/include/scar_qw4_containers.h` | Já em `scar_qw4_containers.h` (enum canônico de sub-IDs `SCARQW41`) |
| `scar_json_parse_i64` | `native/include/scar_codec_internal.h` | Já em `scar_codec_internal.h` (parser overflow-safe JSON `int64_t` em `scar_safetensors.c`; promover no 2º chamador direto) |
| `SCAR_QW4_STEP_KNOWN_MASK` | `native/include/scar_qw4_engine.h` | Já em `scar_qw4_engine.h` (máscara `0x0003u` usada por `scar_qw4_validate_step_flags`, Wave D1) |
| `SCAR_QW4_MOE_IND_COUNT` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (contagem canônica `7u` de slots `ScarGpuIndirectArgs` em `scar_qw4_metal.mm`) |
| `scar_qw4_cpu_set_readout_params` | `native/include/scar_qw4_engine.h` | Já na C ABI pública (`scar_qw4_engine.h`; ligado via `scar_qw4_agent.c`, promover no 2º chamador direto) |
| `scar_qw4_metal_set_readout_params` | `native/include/scar_qw4_engine.h` | Já na C ABI pública (`scar_qw4_engine.h`; ligado via `scar_qw4_agent.h`, promover no 2º chamador direto) |
| `scar_qw4_metal_save_state_file` | `native/include/scar_qw4_engine.h` | Já na C ABI pública (`scar_qw4_engine.h`; ligado via `scar_qw4_agent.h`, promover no 2º chamador direto) |
| `scar_qw4_metal_load_state_file` | `native/include/scar_qw4_engine.h` | Já na C ABI pública (`scar_qw4_engine.h`; ligado via `scar_qw4_agent.h`, promover no 2º chamador direto) |
| `scar_qw4_prefix_cache_clear` | `native/include/scar_qw4_agent.h` | Já na C ABI pública (`scar_qw4_agent.h`; wrapper sobre `scar_qw4_prefix_cache_purge`) |
| `scar_qw4_prefix_cache_bump_uscar_epoch` | `native/include/scar_qw4_agent.h` | Já na C ABI pública (`scar_qw4_agent.h`; wrapper GDPR sobre `scar_qw4_prefix_cache_purge`, testado em Gate 30) |
| `scar_qw4_prefix_cache_put` | `native/include/scar_qw4_agent.h` | Já na C ABI pública (`scar_qw4_agent.h`; inserção LRU RAM+disco `is_root=0`, testada em Gate 30; promover no 2º chamador externo) |
| `SCAR_QW4_DISK_PREFIX_CACHE_MAX_MB` | `native/include/scar_qw4_agent.h` | Já em `scar_qw4_agent.h` (teto CLI `16384u` MiB para `--disk-cache-mb` em `scar_qw4_serve.c`) |
| `scar_qw4_cpu_uscar_remember_tokens` | `native/include/scar_qw4_engine.h` | Já na C ABI pública (ligado via `scar_qw4_agent.c` + Gate 30, Wave D1) |
| `scar_qw4_cpu_uscar_drain_biorth` | `native/include/scar_qw4_engine.h` | Já na C ABI pública (ligado via `scar_qw4_agent.c` + Gate 30, Wave D1) |
| `scar_qw4_cpu_uscar_get_stats` | `native/include/scar_qw4_engine.h` | Já na C ABI pública (ligado via `scar_qw4_agent.c` + Gate 30, Wave D1) |
| `scar_qw4_metal_uscar_remember_tokens` | `native/include/scar_qw4_engine.h` | Já na C ABI pública (ligado via `scar_qw4_agent.h` + Gate 27p, Wave D1) |
| `scar_qw4_metal_uscar_drain_biorth` | `native/include/scar_qw4_engine.h` | Já na C ABI pública (ligado via `scar_qw4_agent.h` + Gate 27p, Wave D1) |
| `scar_qw4_metal_uscar_get_stats` | `native/include/scar_qw4_engine.h` | Já na C ABI pública (ligado via `scar_qw4_agent.h` + Gate 27p, Wave D1) |

### Estado 3 — Dívida DRY Aberta
- **0 itens.**
