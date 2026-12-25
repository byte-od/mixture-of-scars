# Categoria F2 — Containers Qwen4-SCache (`SCARQW41`/`SCARENG1`/`SCARBPE1`/`SCARQW4S`/`SCARQW4P`), `Safetensors` & `ScarJsonCursor`

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `F2`** · **`163` Estado 1 + `17` Estado 2 = `180` símbolos (`0` Estado 3)**

## Categoria F2 — Containers Qwen4-SCache (`SCARQW41`/`SCARENG1`/`SCARBPE1`/`SCARQW4S`/`SCARQW4P`), `Safetensors` & `ScarJsonCursor`

### Estado 1 — Canônico Compartilhado (Reuso Obrigatório, Zero Bypass)
| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `SCAR_MOE_MAX_TOPK` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto canônico `8u` de MoE Top-K para PoC externa (`SCAR_MOS_MAX_TOPK = 4u` soberano intocado) |
| `SCAR_QW4_VACUUM_TOKEN_SENTINEL` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Sentinela `0xFFFFFFFFu` de vácuo/abstenção epistêmica em vocabulários `uint32_t` (`V=248320`) |
| `SCAR_QW4_RECENT_RING_CAP` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Capacidade fixa `64u` do anel anti-loop recente de tokens Qw4 (`scar_qw4_engine_cpu.c` + `scar_qw4_metal.mm` + `scar_infer_shaders.metal`) |
| `SCAR_QW4_SAMP_NUM_TGS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Grade canônica `64u` TGs para estágios paralelos 1–2 do sampler `Tsallis-1.5` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm` + testes) |
| `SCAR_QW4_SAMP_MAX_CANDS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Capacidade SRAM `1024u` de candidatos filtrados no sampler `Tsallis-1.5` com fallback full-vocab (`scar_infer_shaders.metal` + `scar_qw4_metal.mm` + testes) |
| `SCAR_QW4_PREFILL_MAX_BATCH` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto canônico `128u` de lote de prompt prefill Wave C/B2 (`scar_infer_shaders.metal` + `scar_qw4_metal.mm` + testes) |
| `SCAR_QW4_GEMM_TM` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Largura de micro-tile de tokens `8u` para `k_qw4_block_gemm` + `k_qw4_moe_group_sort` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm` + testes) |
| `SCAR_QW4_RAW_GEMM_TM` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Largura de micro-tile de tokens `8u` para `k_qw4_raw_f16_gemm` Wave B1/B2 (`scar_infer_shaders.metal` + `scar_qw4_metal.mm` + testes) |
| `SCAR_QW4_GEMV_ROWS_PER_TG` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Largura canônica `8u` linhas/TG (`2` linhas/SIMDgroup) para `k_qw4_block_gemv` e CUDA `k_qw4_raw_f16_gemv` (Metal `k_qw4_raw_f16_gemv` usa `SCAR_QW4_RAW_GEMV_ROWS_PER_TG = 16u`, Wave B2/2J-4) |
| `SCAR_QW4_GEMM_ROWS_PER_TG` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Largura canônica `4u` linhas/TG (`1` linha/SIMDgroup) para `k_qw4_block_gemm` e `k_qw4_raw_f16_gemm` (Wave B2, MSL + host + testes) |
| `SCAR_QW4_SGM_TM` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Largura de tile `64u` tokens/TG do kernel `k_qw4_block_gemm_i4_sgm` e `k_qw4_moe_group_sort` (`scar_qw4_metal.mm`, Gates 27x/27y/27ae/27ah, Wave 2F-2/2J-2) |
| `SCAR_QW4_SGM_ROWS_PER_TG` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Largura `64u` linhas/TG (`4` SGs × `32x32` ou `4×1` `16x32` half-skip) de `k_qw4_block_gemm_i4_sgm` (`scar_infer_shaders.metal`, `scar_qw4_metal.mm`, Gates 27x/27ah, Wave 2F-2/2J-2) |
| `SCAR_QW4_SGM_RAW_TM` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Largura de tile `32u` tokens/TG de `k_qw4_raw_f16_gemm_sgm` (`scar_infer_shaders.metal`, `scar_qw4_metal.mm`, Gates 27x/27ah, Wave 2J-2) |
| `SCAR_QW4_SGM_RAW_ROWS_PER_TG` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Largura `32u` linhas/TG (`4` SGs × `16x16`, `<= 16 KiB` SRAM) de `k_qw4_raw_f16_gemm_sgm` preservando `32` TGs em `hc_down [256×8192]` (`scar_infer_shaders.metal`, `scar_qw4_metal.mm`, Gates 27x/27ah, Wave 2J-2) |
| `SCAR_QW4_SGM_HOLDER_REL_TOL_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Tolerância relativa `5.0e-4f` (~meio-ULP FP16 `< 1e-3` Gate 27x) da guarda Hölder por célula (`scar_core_qw4_sgm_holder_fail_f32` + Gate 29 L1, Wave 2J-2) |
| `SCAR_QW4_SGM_HOLDER_MIN_ABS_BITS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso `0x08800000u` (`2^-110`, FTZ-imune em Apple AGX) de `|raw_v|` na guarda Hölder por célula (`scar_core_qw4_sgm_holder_fail_f32` + Gate 29 L1, Wave 2J-2) |
| `scar_core_qw4_sgm_holder_fail_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Guarda Hölder Law-7 por célula bit-level FTZ-imune (NaN/Inf/negativo/`±0.0`/subnormal/overflow) compartilhada por `k_qw4_block_gemm_i4_sgm`, `k_qw4_raw_f16_gemm_sgm` e Gate 29 L1 (Wave 2J-2) |
| `SCAR_QW4_MOE_MAX_ASSIGN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Capacidade fixa `1024u` (`128 * 8`) de atribuições MoE por lote (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `SCAR_QW4_MOE_SORT_EID_SHIFT` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Deslocamento `10u` (`log2(SCAR_QW4_MOE_MAX_ASSIGN)`) para empacotamento `(eid << 10) \| (b << 3) \| k` em `k_qw4_moe_group_sort` + `static_assert` em `scar_qw4_metal.mm` (Wave B2) |
| `SCAR_QW4_MOE_IND_PREP_GU` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice indireto `0u` de `k_qw4_gemv_prep_tiles` MoE `gate_up` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `SCAR_QW4_MOE_IND_SCAR_GU` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice indireto `1u` de `k_qw4_gemv_prep_scar` MoE `gate_up` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `SCAR_QW4_MOE_IND_GU` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice indireto `2u` de `k_qw4_block_gemm` MoE `gate_up` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `SCAR_QW4_MOE_IND_ACT` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice indireto `3u` de `k_qw4_elem_op` porta $C^1$ MoE (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `SCAR_QW4_MOE_IND_PREP_DN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice indireto `4u` de `k_qw4_gemv_prep_tiles` MoE `down` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `SCAR_QW4_MOE_IND_SCAR_DN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice indireto `5u` de `k_qw4_gemv_prep_scar` MoE `down` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `SCAR_QW4_MOE_IND_DN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice indireto `6u` de `k_qw4_block_gemm` MoE `down` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `SCAR_QW4_MOE_IND_COUNT` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Contagem canônica `7u` de slots `ScarGpuIndirectArgs` (`scar_math_2e_core.inc` + `scar_qw4_metal.mm` + `test_metal_phase1.mm`) |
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
| `scar_hash_bytes_fnv1a64_triple` | `native/include/scar_codec_internal.h` | C11 / C++20 | Hash FNV-1a 64-bit 3-buffers `a \|\| b \|\| c` zero-copy compartilhado por `SCARQW4P v1/v2/v3` e `PrefixCache` (Wave 2D-2) |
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
| `scar_qw4_state_compute_geom_hash` | `native/include/scar_codec_internal.h` | C11 / C++20 | Fingerprint FNV1a-64 de pesos + geometria + dinâmica + `uscar_fingerprint` (`scar_qw4_containers.c` + C99 + Metal) |
| `ScarQw4DiskPrefixHeaderV1` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Cabeçalho binário 64B Law-1 `SCARQW4P v1` de prefixo persistente em disco com `tokens_crc32`, `model_geom_hash` e `uscar_fingerprint` |
| `scar_qw4_disk_prefix_calc_total_bytes` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Calculadora 64B-alinhada overflow-safe do tamanho total `SCARQW4P v1` (`scar_qw4_containers.c` + `scar_qw4_agent.c` + Gate 30) |
| `scar_qw4_disk_prefix_pack_buf` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Empacotador auto-validado `SCARQW4P v1` (`tokens` + pad 64B + `SCARQW4S` + dual CRC32; `scar_qw4_containers.c` + `scar_qw4_agent.c` + Gate 30) |
| `scar_qw4_disk_prefix_validate_header` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Validador Law-1 de cabeçalho 64B `SCARQW4P v1` + disjunção de 3 spans (`scar_qw4_containers.c` + `scar_qw4_agent.c` + Gate 30) |
| `scar_qw4_disk_prefix_validate_buf` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Validador completo Law-1 + CRC32 + coerência `step_idx == n_tokens` de buffer `SCARQW4P v1` (`scar_qw4_containers.c` + `scar_qw4_agent.c` + Gate 30) |
| `SCAR_QW4_HC4_MEAN_SCALE_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Fator `0.25f` de média de 4 streams HC (`C99` + `MSL` + `CUDA`, Step 2B) |
| `scar_qw4_validate_raw_tensor_bytes` | `native/include/scar_qw4_containers.h` | C11 / C++20 / CUDA | Validador fail-closed de tensores brutos FP32/FP16/I64 (`C99` + `Metal` + `CUDA`, Step 2B) |
| `SCAR_QW4_SAMP_META_WORDS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Contagem canônica `5u` de palavras `uint32_t` de `d_sample_meta` (`chosen, is_vac, supp, max_p, cap_m8`; `scar_qw4_metal.mm` + `scar_qw4_cuda.cu` + `test_metal_phase1.mm`, Wave 2D-3) |
| `SCAR_QW4_SAMP_FILTER_MARGIN_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Margem `2.0001f` do filtro exato `Tsallis-1.5` (`MSL` + `CUDA`, Step 2B) |
| `SCAR_QW4_FAST_TILE_E_SPAN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Amplitude binária `64` em `2^E` do fast-path GEMV (`MSL` + `CUDA`, Step 2B) |
| `SCAR_QW4_FAST_BS_MIN_BITS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso `0x38800000u` (`2^-14`) de escala FP16 normal (`MSL` + `CUDA`, Step 2B) |
| `SCAR_QW4_FAST_PDOT_MAX_BITS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `0x67800000u` (`2^+80`) anti-overflow `FWHT_WIDE` (`MSL` + `CUDA`, Step 2B) |
| `SCAR_QW4_RAW_FAST_ABS_LO_BITS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso `0x2B800000u` (`2^-40`) fast-path FP16 (`MSL` + `CUDA`, Step 2B) |
| `SCAR_QW4_RAW_FAST_ABS_HI_BITS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `0x53800000u` (`2^+40`) fast-path FP16 (`MSL` + `CUDA`, Step 2B) |
| `SCAR_QW4_STATE_VERSION_V2` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Versão `2u` do container `SCARQW4S` com `ScarRingBank` particionado e omissão de bancos efêmeros (`scar_qw4_containers.c` + Gate 31, Wave 2D-0) |
| `scar_qw4_state_v2_pack_rsv0` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Empacotador `reserved[0]` de `SCARQW4S v2` (`scar_qw4_containers.c` + Gate 33, Wave 2D-0/2D-2) |
| `scar_qw4_state_v2_num_banks` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Extrator de `num_banks` de `hdr.reserved[0]` em `SCARQW4S v2` (`scar_qw4_containers.c` + Gate 31, Wave 2D-0) |
| `scar_qw4_state_v2_persisted_slots` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Extrator de `persisted_slots` de `hdr.reserved[0]` em `SCARQW4S v2` (`scar_qw4_containers.c` + Gate 31, Wave 2D-0) |
| `scar_qw4_state_v2_biorth_buckets` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Extrator de `biorth_buckets` de `hdr.reserved[0]` em `SCARQW4S v2` (`scar_qw4_containers.c`, Wave 2D-0) |
| `SCAR_QW4_DISK_PREFIX_VERSION_V2` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Versão `2u` do container persistente `SCARQW4P v2` (`(tokens, route_ids)` + pareamento estrito `SCARQW4S v2`, `scar_qw4_containers.c` + Gate 32, Wave 2D-1) |
| `scar_qw4_disk_prefix_calc_total_bytes_ex` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Calculadora 64B-alinhada overflow-safe `SCARQW4P v1/v2/v3` (`scar_qw4_containers.c` + `scar_qw4_agent.c` + Gates 32/33, Wave 2D-1/2D-2) |
| `scar_qw4_disk_prefix_pack_buf_ex` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Empacotador auto-validado `SCARQW4P v1/v2/v3` com `route_ids_opt` + `route_tags_opt` e simulador causal (`scar_qw4_containers.c` + `scar_qw4_agent.c` + Gates 32/33, Wave 2D-1/2D-2) |
| `SCAR_QW4_STATE_FLAG_RING_FP16` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Flag `0x02u` de `SCARQW4S v2` ativando `Ring K/V FP16` + `sc_rkvexp` (`scar_qw4_internal.h` + `scar_qw4_containers.c` + `scar_qw4_agent.c`, Wave 2D-2) |
| `SCAR_QW4_STATE_FLAG_RING_ELASTIC` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Flag `0x04u` de `SCARQW4S v2` ativando `Bank 0` elástico 2-Zonas + `sc_rbirth` mesmo em `nb==1` (`scar_qw4_internal.h` + `scar_qw4_containers.c` + Gate 34, Wave 2D-3) |
| `SCAR_QW4_STATE_FLAG_HAS_RING_TAG` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Flag `0x08u` de `SCARQW4S v2` ativando `sc_rtag` (`ArtifactRing` `SUPERSEDE`; `scar_qw4_internal.h` + `scar_qw4_containers.c` + `scar_qw4_agent.c`, Wave 2D-2) |
| `SCAR_QW4_STATE_FLAG_BIORTH_SLIM` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Flag `0x10u` de `SCARQW4S v2` slim zero-poles com `sc_biorth_knorm` empacotado 32-bit (`scar_qw4_internal.h` + `scar_qw4_containers.c` + Gates 31/33, Wave 2H-1) |
| `SCAR_QW4_STATE_FLAG_V2_ACTIVE_MASK` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Máscara ativa `0x1Fu` (`HAS_ENGRAM \| RING_FP16 \| RING_ELASTIC \| HAS_RING_TAG \| BIORTH_SLIM`, Wave 2H-1) |
| `scar_qw4_biorth_recompute_ginv_head_f64` | `native/include/scar_qw4_internal.h` | C11 / C++20 | Solver Cholesky FP64 por cabeça `(G + lam I)^{-1}` + `u_loo` com guarda de envelope SPD Woodbury (`scar_qw4_containers.c` + `scar_qw4_engine_cpu.c` + Gate 37, Wave 2H-1) |
| `scar_qw4_disk_prefix_prepare_preamble_ex` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Construtor zero-copy de preâmbulo `SCARQW4P v1/v2/v3` com CRC32 encadeado sem clonar `snap_buf` (`scar_qw4_containers.c` + `scar_qw4_agent.c` + Gate 37, Wave 2H-1) |
| `SCAR_QW4_DISK_PREFIX_VERSION_V3` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Versão `3u` de `SCARQW4P` (`(tokens, route_ids, route_tags)` pareado com `SCARQW4S v2 HAS_RING_TAG`, Wave 2D-2) |
| `scar_qw4_disk_prefix_expected_version` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Mapeador bijetivo `const ScarQw4StateHeaderV1* -> v1/v2/v3` (`scar_qw4_containers.c` + `scar_qw4_agent.c`, Wave 2D-2) |
| `scar_qw4_disk_prefix_key_bytes_u64` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Calculadora 64-bit overflow-safe de bytes de chave `4*n`/`5*n`/`9*n` (`scar_qw4_containers.c` + `scar_qw4_agent.c` + `scar_test_qw4_reseal_disk_prefix_crcs` em Gates 32/33, Wave 2D-2) |
| `ScarQw4StateLayerLayout` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Layout canônico 64B-alinhado de todos os segmentos de camada `SCARQW4S v1/v2` (`scar_qw4_containers.c` + Gates 31/33, Wave 2D-2) |
| `scar_qw4_state_calc_layer_layout` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Calculadora única de offsets/tamanhos de segmentos `SCARQW4S v1/v2` (`scar_qw4_containers.c` + Gates 31/33, Wave 2D-2) |
| `scar_bpe_encode_alloc_capped` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Codificador BPE `O(L log L)` single-pass com heap `uint64_t` (`2*L`) e cap estrito (`-2` over-cap, `-3` vazio/inencodável, `-1` OOM; `agent.c` + `infer.c` + `serve.c` + Gate 36, Wave 2E-1) |
| `SCAR_QW4_PREFIX_CACHE_MAX_TOKENS` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Teto canônico `262144u` (`256K`) de tokens de prefixo `SCARQW4P v1/v2/v3` + `PrefixCache` + `serve` (Wave 2E-1) |
| `SCAR_QW4_SAL_DECAY_MIN_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso canônico `0.9f` de `--sal-decay` (`scar_core_qw4_clamp_sal_decay_f32` + `scar_qw4_validate_engine_config` + `scar_qw4_tool_common.h`, Wave 2E-1) |
| `SCAR_QW4_SAL_DECAY_MAX_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto canônico `0.99999f` de `--sal-decay` (`scar_core_qw4_clamp_sal_decay_f32` + `scar_qw4_validate_engine_config` + `scar_qw4_tool_common.h`, Wave 2E-1) |
| `scar_find_bytes` | `native/include/scar_codec_internal.h` | C11 / C++20 | Busca de subsequência de bytes limitada por comprimento (NUL-safe, zero `strstr`/`strlen`; `scar_qw4_agent.c` + `scar_qw4_infer.c` + `scar_qw4_serve.c`, Wave 2E-1) |
| `SCAR_QW4_MOE_GROUP_MAX_BATCH` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Janela cross-microbatch MoE `2048u` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm` + Gates `27y`/`27ae`, Wave 2F-3/2I-3) |
| `SCAR_QW4_MOE_GROUP_MAX_ASSIGN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Capacidade `16384u` (`2048 * 8`) de atribuições MoE cross-microbatch (`scar_infer_shaders.metal` + `scar_qw4_metal.mm` + Gates `27y`/`27ae`, Wave 2F-3/2I-3) |
| `SCAR_QW4_MOE_COUNT_SORT_MAX_E` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `1024u` de especialistas para counting sort SRAM em `k_qw4_moe_group_sort` (`MSL` + `scar_qw4_metal.mm` + Gate `27y`, Wave 2F-3) |
| `SCAR_QW4_SLAB_STREAM_MIN_S` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limiar `128u` de tokens para streaming assíncrono contíguo `LayerMoESlab` (`scar_qw4_metal.mm` + Gate `27y`, Wave 2F-3/2H-1) |
| `SCAR_QW4_SGM_MIN_BATCH` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limiar mínimo `4u` de batch para SGM Apple7+ (`qw4_can_use_i4_sgm_batch` + `qw4_can_use_raw_f16_sgm` + Gate `27ai`, Wave 2J-3) |
| `SCAR_QW4_SPEC_MAX_DRAFT` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Horizonte máximo `8u` de rascunho especulativo (`scar_qw4_agent.c` + `scar_qw4_tool_common.h` + Gate `38`, Wave 2J-3) |
| `SCAR_QW4_SPEC_MAX_BATCH` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Lote máximo `9u` (`1 + MAX_DRAFT`) de verificação especulativa (`engine.h` + `agent.h` + `metal.mm` + `infer.c` + `serve.c` + Gates `38`/`27ai`, Wave 2J-3) |
| `SCAR_QW4_SPEC_RING_CAP` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Janela circular `O(1)` `32768u` do rascunhador `ScarQw4TokenDrafter` (`scar_qw4_agent.c` + Gate `38`, Wave 2J-3) |
| `scar_core_qw4_spec_draft_horizon` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Seletor adaptativo de horizonte especulativo via `match_len` + `m_8`/`max_prob` + vácuo (`scar_qw4_agent.c` + Gate `38`, Wave 2J-3) |
| `scar_core_qw4_spec_accept_match` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Predicado único lossless de aceite especulativo (`scar_qw4_engine_cpu.c` + `scar_qw4_metal.mm` + Gate `38`, Wave 2J-3) |
| `SCAR_QW4_SC_CTRL_Q15_ONLY_SB0` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Bit `0x04000000u` restringindo reforço Q15 em `6c_chunk` ao token garantido `sb==0` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`, Wave 2J-3) |
| `SCAR_QW4_RAW_GEMV_ROWS_PER_TG` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `16u` linhas/TG (`4` linhas/SG em `rows >= 512`) de `k_qw4_raw_f16_gemv` (`scar_math_2e_core.inc` + `MSL` + Gate `39`, Wave 2J-4) |
| `scar_core_qw4_raw_gemv_rows_per_sg` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Seletor adaptativo `{1, 2, 4}` linhas/SG (`rows < 64`, `64..511`, `>= 512`) de `k_qw4_raw_f16_gemv` preservando ocupação multi-core (`scar_math_2e_core.inc` + `MSL` + Gate `39`, Wave 2J-4 R4) |
| `scar_core_qw4_raw_gemv_rows_per_tg` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Largura adaptativa `{4, 8, 16}` linhas/TG de `k_qw4_raw_f16_gemv` (`scar_qw4_metal.mm` + Gates `39`/`27n`, Wave 2J-4 R4) |
| `scar_core_qmc_iso_unit_rms_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Coordenada Zero-Gaussiana isotrópica `[-sqrt(3), +sqrt(3)]` de RMS unitário via `SplitMix64` (`scar_qw4_convert.c` + Gate `39`, Wave 2J-4 R4) |
| `SCAR_QW4_SGM_LAT_F16_SCALE_EXP_MIN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso `3u` (`2^-12`) de expoente FP16 normal para `E8`/`D4` em `k_qw4_block_gemm_i4_sgm` (`MSL` + Gate `39`, Wave 2J-4) |
| `SCAR_QW4_SGM_BLOCK_MIN_ROWS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso `16u` de linhas para despacho `k_qw4_block_gemm_i4_sgm` (`scar_qw4_metal.mm` + Gate `39`, Wave 2J-4) |
| `SCAR_QW4_SGM_BLOCK_MIN_BPR` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso `4u` (`padded_cols >= 256`) de blocos por linha para amortização de barreiras SGM (`scar_qw4_metal.mm` + Gate `39`, Wave 2J-4) |
| `SCAR_QW4_SGM_MOE_MIN_BATCH` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limiar `16u` de tokens em janela MoE agrupada para despacho SGM (`scar_qw4_metal.mm` + Gate `39`, Wave 2J-4) |
| `SCAR_QW4_ELEM_MODE_CALIB_ACCUM` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Modo `11u` Zero-Sync `2^E` de acumulação empírica `SCARQW4C` em `k_qw4_elem_op` (`MSL` + `scar_qw4_metal.mm` + `scar_qw4_cuda.cu` + Gate `39`, Wave 2J-4) |
| `SCAR_QW4_MAX_LAYERS` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Teto canônico `1024u` de camadas em containers/ferramentas Qw4 (`SCARQW41`, `SCARQW4S`, `SCARQW4C`, `scar-qw4-convert`, Wave 2J-4 R2) |
| `SCAR_QW4_MAX_DIM` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Teto canônico `65536u` de `d_model`/linhas raw I64 em containers/ferramentas Qw4 (`SCARQW41`, `SCARQW4S`, `SCARQW4C`, `convert`, `tool_common`, Wave 2J-4 R2) |
| `SCAR_QW4_MAX_EXPERTS` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Teto canônico `4096u` de especialistas por camada em containers/ferramentas Qw4 (`SCARQW41`, `LayerMoESlab`, `SCARQW4C`, `convert`, Wave 2J-4 R2) |
| `SCAR_QW4_CALIB_MAGIC` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Magic 8B `"SCARQW4C"` do container Law-1 de calibração empírica (`scar_qw4_containers.h/.c`, Wave 2J-4) |
| `SCAR_QW4_CALIB_VERSION` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Versão `1u` do container `SCARQW4C` (`scar_qw4_containers.h/.c`, Wave 2J-4) |
| `SCAR_QW4_CALIB_MAX_TOKENS` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Teto `8192u` de tokens de calibração em `SCARQW4C` (`containers.c` + `internal.h` + `infer.c` + Gate `39`, Wave 2J-4) |
| `SCAR_QW4_CALIB_MAX_LAYERS` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Teto `SCAR_QW4_MAX_LAYERS` (`1024u`) de camadas em `SCARQW4C` (`containers.h/.c` + `internal.h`, Wave 2J-4 R2) |
| `SCAR_QW4_CALIB_MAX_DIM` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Teto `SCAR_QW4_MAX_DIM` (`65536u`) de `d_model` em `SCARQW4C` (`containers.h/.c` + `internal.h`, Wave 2J-4) |
| `SCAR_QW4_CALIB_MAX_EXPERTS` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Teto `SCAR_QW4_MAX_EXPERTS` (`4096u`) de especialistas por camada em `SCARQW4C` (`containers.h/.c` + `internal.h`, Wave 2J-4) |
| `ScarQw4CalibHeaderV1` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Cabeçalho binário 64B Law-1 zero-padding de `SCARQW4C` (`containers.h/.c` + Gate `39`, Wave 2J-4) |
| `ScarQw4CalibView` | `native/include/scar_qw4_containers.h` | C11 / C++20 | View validada `mmap` de `SCARQW4C` (`containers.h/.c` + `scar-qw4-convert` + Gate `39`, Wave 2J-4) |
| `scar_qw4_calib_pack_to_buf` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Empacotador auto-validado 64B-alinhado de `SCARQW4C` (`containers.h/.c` + Gate `39`, Wave 2J-4) |
| `scar_qw4_calib_write_file_atomic` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Escritor atômico Law-10 `O_EXCL` de `.qw4cal` (`containers.h/.c` + `infer.c` + `convert.c` + Gate `39`, Wave 2J-4) |
| `scar_qw4_calib_view_bind` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Validador Law-1 `sNaN`-safe de `SCARQW4C` (`containers.h/.c` + `convert.c` + Gate `39`, Wave 2J-4) |
| `SCAR_QW4_SGM_POST_SCAR_CANCEL_RATIO_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Razão `0.00390625f` (`2^-8`) de cancelamento pós-`(scar + spike)` em `scar_core_qw4_sgm_post_scar_fail_f32` (`scar_math_2e_core.inc` + Gate `39`, Wave 2J-4 R4) |
| `scar_core_qw4_sgm_post_scar_fail_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Guarda Law-7 bilinear pós-`(scar + spike)` FTZ-imune combinando Hölder + cancelamento `>= 8` bits contra truncamento FP16 (`scar_infer_shaders.metal` + Gate `39`, Wave 2J-4 R4) |

### Estado 2 — Uso Único (`<= 1` uso direto ou `1` TU local, Alvo de Promoção Definido)
| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `ScarQw4SubId` | `native/include/scar_qw4_containers.h` | Já em `scar_qw4_containers.h` (enum canônico de sub-IDs `SCARQW41`) |
| `scar_json_parse_i64` | `native/include/scar_codec_internal.h` | Já em `scar_codec_internal.h` (parser overflow-safe JSON `int64_t` em `scar_safetensors.c`; promover no 2º chamador direto) |
| `SCAR_QW4_STATE_FLAG_V2_KNOWN_MASK` | `native/include/scar_qw4_containers.h` | Já em `scar_qw4_containers.h` (máscara `0x1Fu` de flags v2, Wave 2H-1) |
| `scar_hash_bytes_fnv1a32_nonzero` | `native/include/scar_codec_internal.h` | Já em `scar_codec_internal.h` (hash FNV-1a 32-bit `0 -> 1u` para tags `ArtifactRing`, `1×` em `qw4_extract_artifact_path_tag`, Wave 2D-2) |
| `qw4_state_load_sorted_unique_births` | `native/src/c99/scar_qw4_containers.c` | Já em `scar_qw4_containers.c` (leitor/ordenador `qsort` + unicidade estrita de `ring_birth` elástico, `3×` local em `SCARQW4S v2` e `SCARQW4P v2/v3`, Wave 2D-3) |
| `SCAR_QW4_SGM_RAW_MIN_ROWS` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (piso `8u` linhas para despacho `k_qw4_raw_f16_gemm_sgm`, `1×` em `scar_qw4_metal.mm`, Wave 2F-2) |
| `SCAR_QW4_SGM_MAX_EXP_SPAN` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (span máximo `8` de `tile_e` para `k_qw4_block_gemm_i4_sgm`, `1×` em MSL, Wave 2F-2) |
| `SCAR_QW4_SGM_F16_SCALE_EXP_MIN` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (piso `1u` `2^-14` de expoente FP16 normal de `block_scale`, `1×` em MSL, Wave 2F-2) |
| `SCAR_QW4_SGM_F16_SCALE_EXP_MAX` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (teto `26u` `2^12` anti-overflow de `8*bs` em `half`, `1×` em MSL, Wave 2F-2) |
| `SCAR_QW4_SPEC_H2_SIZE` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (tabela 2-gram `65536u` em `ScarQw4TokenDrafter`, Wave 2J-3) |
| `SCAR_QW4_SPEC_H4_SIZE` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (tabela 4-gram `65536u` em `ScarQw4TokenDrafter`, Wave 2J-3) |
| `SCAR_QW4_SPEC_MAX_HOPS` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (limite `16u` saltos na cadeia 2-gram `O(1)` em `scar_qw4_agent.c`, Wave 2J-3) |
| `SCAR_QW4_SPEC_MAX_MATCH_EXT` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (extensão reversa máxima `16u` tokens em `scar_qw4_agent.c`, Wave 2J-3) |
| `scar_core_qw4_bank_ctrl_q15_only_sb0` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (extrator bit 26 `Q15_ONLY_SB0` em `k_qw4_scache_mh_recall_chunk`, Wave 2J-3) |
| `scar_qw4_calib_validate_raw_f32_nonneg` | `native/src/c99/scar_qw4_containers.c` | `native/include/scar_codec_internal.h` (validador bit-level `sNaN`/`-0.0f`-safe de vetores FP32 `>= 0` em `scar_qw4_calib_pack_to_buf`, Wave 2J-4) |
| `scar_qw4_calib_bits_is_nonneg_finite_u32` | `native/src/c99/scar_qw4_containers.c` | `native/include/scar_codec_internal.h` (predicado bit-level `+0.0f` ou positivo finito `sNaN`/`-0.0f`-safe compartilhado por `pack_to_buf` e `view_bind`, `2×` local em `scar_qw4_containers.c`, Wave 2J-4) |
| `scar_qw4_calib_validate_le32_nonneg_padded` | `native/src/c99/scar_qw4_containers.c` | `native/include/scar_codec_internal.h` (validador unificado de vetor LE32 `>= 0` + tail-padding 64B zero em `scar_qw4_calib_view_bind`, `2×` local em `scar_qw4_containers.c`, Wave 2J-4) |

### Estado 3 — Dívida DRY Aberta
- **0 itens.**
