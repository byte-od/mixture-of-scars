# Categoria F3 — Motor Qwen4-SCache (`scar_qw4_engine.h`, `scar_qw4_internal.h`), Camada Agêntica (`scar_qw4_agent.h`) & Ferramentas

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `F3`** · **`191` Estado 1 + `12` Estado 2 = `203` símbolos (`0` Estado 3)**

## Categoria F3 — Motor Qwen4-SCache (`scar_qw4_engine.h`, `scar_qw4_internal.h`), Camada Agêntica (`scar_qw4_agent.h`) & Ferramentas

### Estado 1 — Canônico Compartilhado (Reuso Obrigatório, Zero Bypass)
| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `SCAR_QW4_MIN_RING_LEN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso canônico `4u` da capacidade do `SlidingRing` SCache Qw4 (`scar_qw4_engine.h` + `scar_qw4_infer.c` + testes) |
| `SCAR_QW4_MAX_RING_LEN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto canônico `2048u` da capacidade do `SlidingRing` SCache Qw4 (`scar_qw4_engine.h` + `C99` + `MSL` + `CUDA` + Gate 31, Wave 2D-0) |
| `SCAR_QW4_MAX_BIORTH_SLOTS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto canônico `256u` da roda dupla biortogonal SCache Qw4 (`scar_qw4_engine.h` + `scar_qw4_engine_cpu.c` + `scar_infer_shaders.metal`) |
| `SCAR_QW4_MAX_HEAD_DIM` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto canônico `1024u` de `head_dim` QSA/SCache GQA (`scar_qw4_engine.h` + `scar_infer_shaders.metal`) |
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
| `scar_qw4_cpu_state_geom_hash` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Consulta ao vivo do `model_geom_hash` (incl. `.uscar v2`) no motor C99 (`scar_qw4_engine_cpu.c` + `scar_qw4_agent.c` + Gate 30 + Gate 27l) |
| `scar_qw4_cpu_uscar_fingerprint` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Consulta ao vivo do fingerprint 64-bit `.uscar v2` no motor C99 (`scar_qw4_engine_cpu.c` + `scar_qw4_agent.c` + Gate 30 + Gate 27l) |
| `scar_qw4_metal_state_geom_hash` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Consulta ao vivo do `model_geom_hash` (incl. `.uscar v2`) no motor Metal (`scar_qw4_metal.mm` + `scar_qw4_agent.h` + Gate 27l) |
| `scar_qw4_metal_uscar_fingerprint` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Consulta ao vivo do fingerprint 64-bit `.uscar v2` no motor Metal (`scar_qw4_metal.mm` + `scar_qw4_agent.h` + Gate 27l) |
| `SCAR_QW4_DISK_PREFIX_CACHE_MAX_ENTRIES` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Teto canônico `64u` de entradas persistentes `SCARQW4P v1` em `--state-dir` (`scar_qw4_agent.h` + `.c` + `scar_qw4_tool_common.h`) |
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
| `scar_qw4_validate_uscar_remember_args` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Validador fail-closed de `uscar_remember_tokens` (`C99` + `Metal` + `CUDA`, Step 2B) |
| `ScarQw4ScacheLayerSizes` | `native/include/scar_qw4_internal.h` | C11 / C++20 / CUDA | Tamanhos overflow-safe de buffers O(1) `SCache MH` (`C99` + `Metal` + `CUDA`, Step 2B) |
| `scar_qw4_calc_scache_layer_sizes` | `native/include/scar_qw4_internal.h` | C11 / C++20 / CUDA | Calculador único de buffers O(1) `SCache MH` (`C99` + `Metal` + `CUDA`, Step 2B) |
| `scar_qw4_state_bind_init_common` | `native/include/scar_qw4_internal.h` | C11 / C++20 / CUDA | Inicializador único de `ScarQw4StateEngineBind` (`C99` + `Metal` + `CUDA`, Step 2B) |
| `SCAR_QW4_STEP_ROUTE_SHIFT` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Shift `8u` do campo `write_bank` em `step_flags` (`scar_qw4_engine.h` + `C99` + `Metal` + `CUDA` + testes, Wave 2D-0) |
| `SCAR_QW4_STEP_ROUTE_MASK` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Máscara `0x0F00u` do campo `write_bank` em `step_flags` (`scar_qw4_engine.h` + `scar_qw4_step_flags_route_bank`, Wave 2D-0) |
| `SCAR_QW4_STEP_KNOWN_MASK` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Máscara `0x0F03u` de bits conhecidos em `step_flags` (`scar_qw4_validate_step_flags_ex`, Wave D1/2D-0) |
| `scar_qw4_step_flags_route_bank` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Extrator canônico de `write_bank` em `step_flags` (`C99` + `Metal` + `CUDA`, Wave 2D-0) |
| `scar_qw4_validate_ring_banks` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Validador único fail-closed de partição `ScarRingBank` (`K=1 => PROMOTE`, ordem canônica, `persisted`, `min_prom_cap`, `min_prom_evict_step`; `scar_qw4_engine.h` + `scar_qw4_containers.c` + Gate 31, Wave 2D-0) |
| `scar_qw4_validate_bank_clear_mask` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Validador único fail-closed de `bank_clear_mask` preservando invariantes `SCARQW4S v1` em `K=1` (`C99` + `Metal` + `CUDA`, Wave 2D-0) |
| `scar_qw4_write_bank_specs_to_meta` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Escritor único do espelho `bank_spec[0..nb-1]` em `d_sc_meta` (`scar_qw4_containers.c` + `scar_qw4_metal.mm`, Wave 2D-0) |
| `scar_qw4_scache_clear_banks_host` | `native/include/scar_qw4_internal.h` | C11 / C++20 | Limpeza seletiva O(1) host/UMA de `ScarRingBank` compartilhada por `scar_qw4_engine_cpu.c` e `scar_qw4_metal.mm` (Wave 2D-0) |
| `scar_qw4_validate_step_flags_ex` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Validador fail-closed de `step_flags` + `route_bank < num_banks` (`C99` + `Metal` + `CUDA` + Gate 31, Wave 2D-0) |
| `scar_qw4_validate_prefill_args_ex` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Pré-validador atômico de prefill com `num_banks` (`C99` + `Metal` + `CUDA`, Wave 2D-0) |
| `scar_qw4_cpu_bank_clear_mask` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Limpeza seletiva O(1) de bancos `ScarRingBank` C99 (`scar_qw4_engine_cpu.c` + `scar_qw4_agent.c` + testes, Wave 2D-0) |
| `scar_qw4_metal_bank_clear_mask` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Limpeza seletiva O(1) de bancos `ScarRingBank` Metal (`scar_qw4_metal.mm` + `scar_qw4_agent.h` + Gate 27q, Wave 2D-0) |
| `scar_qw4_cuda_bank_clear_mask` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Limpeza seletiva O(1) de bancos `ScarRingBank` CUDA (`scar_qw4_cuda.cu` + `scar_qw4_agent.h` + Gate C9, Wave 2D-0) |
| `SCAR_QW4_BANK_NONE` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Sentinela `0xFFu` de papel de banco ausente em `ScarQw4RingBankRoles` (`scar_qw4_engine.h` + `scar_qw4_agent.h/.c` + `serve` + `infer` + Gate 32, Wave 2D-1) |
| `ScarQw4RingProfile` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Enum canônico de perfis `ScarRingBank` (`SINGLE`/`THINK`/`AGENT`/`AGENT_PRO`, `scar_qw4_engine.h` + `scar_qw4_tool_common.h` + `serve` + Gates 32/33, Wave 2D-1/2D-2) |
| `ScarQw4RingBankRoles` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Papéis estruturais `{ctx_bank, tool_bank, diag_bank, goal_bank, think_bank, has_supersede, goal_cap}` derivados de `ScarQw4RingBankSpec[]` (`scar_qw4_engine.h` + `scar_qw4_agent.h/.c` + `serve` + `infer`, Wave 2D-1/2D-2) |
| `scar_qw4_parse_ring_profile_str` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Parser fail-closed de `--ring-profile single\|think\|agent\|agent-pro` (`scar_qw4_engine.h` + `scar_qw4_tool_common.h` + Gates 32/33, Wave 2D-1/2D-2) |
| `scar_qw4_apply_ring_profile` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Aplicador transacional floor+slack-shave de partição `ScarRingBank` (`scar_qw4_engine.h` + `scar_qw4_tool_common.h` + Gates 32/33, Wave 2D-1/2D-2) |
| `scar_qw4_ring_bank_roles` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Resolvedor único de `ScarQw4RingBankRoles` (`scar_qw4_engine.h` + `serve` + `infer` + Gates 32/33, Wave 2D-1/2D-2) |
| `scar_qw4_ring_profile_name_from_banks` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Rotulador canônico `single\|think\|agent\|agent-pro\|custom` para `/health` e banner (`scar_qw4_engine.h` + `serve` + Gates 32/33, Wave 2D-1/2D-2) |
| `SCAR_QW4_SPAN_ROLE_TOOL` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Papel estrutural `1u` de span `role=="tool"` em `ScarQw4PromptSpan` (`scar_qw4_agent.h` + `.c` + Gate 32, Wave 2D-1) |
| `ScarQw4PromptSpan` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Span estrutural imune a injeção `{byte_lo, byte_hi, span_role, tag}` (`scar_qw4_agent.h` + `.c` + `serve` + Gates 32/33, Wave 2D-1/2D-2) |
| `scar_qw4_prefix_cache_put_routed` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Inserção LRU RAM+disco em `ScarQw4PrefixCache` chaveada por `(tokens, route_ids_opt, route_tags_opt)` (`scar_qw4_agent.h` + `.c`, Wave 2D-1/2D-2) |
| `scar_qw4_prefix_cache_find_longest_routed` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Busca de maior prefixo estrito `memcmp` em `(tokens, route_ids_opt, route_tags_opt)` (`scar_qw4_agent.h` + `.c` + Gates 32/33, Wave 2D-1/2D-2) |
| `scar_qw4_cached_prefill_routed` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Pipeline único de prefill roteado por runs contíguos + `CLEAR_BEFORE`/`SUPERSEDE_BEFORE` + `SCARQW4P v1/v2/v3` (`scar_qw4_agent.h` + `.c` + `serve` + Gates 32/33 + Gates 27q/27r, Wave 2D-1/2D-2) |
| `scar_qw4_cache_capture_post_turn_routed` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Captura pós-turno `0.0-ULP` com `(route_ids_opt, route_tags_opt)` e desvio obrigatório a Regime B quando `live_think_touched != 0` (`scar_qw4_agent.h` + `.c` + `serve` + Gate 32, Wave 2D-1/2D-2) |
| `scar_qw4_format_chat_prompt_spans` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Wrapper `span_flags=0` sobre `scar_qw4_format_chat_prompt_spans_ex` (`scar_qw4_agent.h` + `.c` + Gate 32, Wave 2D-1/2D-2) |
| `scar_qw4_map_spans_to_token_routes` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Mapeador $\mathcal{O}(n)$ fail-closed de `ScarQw4PromptSpan` para `route_ids[]` + `out_route_tags_opt[]` (`CLEAR_BEFORE`/`SUPERSEDE_BEFORE` + teto `GOAL`; `scar_qw4_agent.h` + `.c` + `serve` + Gates 32/33, Wave 2D-1/2D-2) |
| `ScarQw4LiveThinkRouter` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Roteador 2-fases zero-lag one-shot de `ThinkRing` ao vivo (multi-tag safe) compartilhado por `serve`, `infer` e Gate 32 (Wave 2D-1) |
| `scar_qw4_live_think_router_init` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Inicializador padrão (`starts_in_think=0`) de `ScarQw4LiveThinkRouter` (`scar_qw4_agent.h` + `serve` + `infer` + Gate 32, Wave 2D-1) |
| `scar_qw4_live_think_router_advance` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Avanço por token de `ScarQw4LiveThinkRouter` com sinalização `clear_recent_around_step` em `</think>` (`scar_qw4_agent.h` + `infer` + Gate 32, Wave 2D-1) |
| `scar_qw4_live_think_router_step_token` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Passo roteado com limpeza pré/pós `recent_tokens` em `</think>` compartilhado por `serve` e `infer` (Wave 2D-1) |
| `scar_qw4_live_think_router_wipe_ephemeral` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Limpeza condicional idempotente de `ThinkRing` efêmero compartilhada por `serve` e `infer` (Wave 2D-1) |
| `scar_qw4_banks_have_flag` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Predicado único de presença de flag de política em `ScarQw4RingBankSpec[]` (`C99` + `Metal` + `CUDA` + `scar_qw4_containers.c`, Wave 2D-2) |
| `scar_qw4_validate_bank_set_tag` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Validador único fail-closed de `bank_set_tag` (`C99` + `Metal` + `CUDA` + Gate 33, Wave 2D-2) |
| `scar_qw4_validate_route_step` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Validador per-token fail-closed de `(raw_route, tag)` sem alocação (`scar_qw4_validate_route_ids_ex` + `qw4_disk_prefix_verify_v2_routes`, Wave 2D-2) |
| `scar_qw4_validate_route_ids_ex` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Validador único fail-closed de `(route_ids, route_tags)` com fronteiras `CLEAR_BEFORE`/`SUPERSEDE_BEFORE` (`scar_qw4_agent.c` + Gate 33, Wave 2D-2) |
| `scar_qw4_should_dispatch_biorth` | `native/include/scar_qw4_internal.h` | C11 / C++20 / CUDA | Guarda única de despacho `6b` cobrindo `PROMOTE` e transbordo `FREEZE_ONCE -> Bank 0` (`Metal` + `CUDA`, Wave 2D-2) |
| `scar_qw4_scache_reverse_range_host` | `native/include/scar_qw4_internal.h` | C11 / C++20 | Reversor in-place zero-scratch de faixa de slots `ScarRingBank` (`3×` na rotação 3-reversões de `scar_qw4_scache_compact_remove_tag_host`, Wave 2D-2) |
| `scar_qw4_scache_compact_remove_tag_host` | `native/include/scar_qw4_internal.h` | C11 / C++20 | Compactação cronológica zero-scratch 3-reversões por `ring_tag` compartilhada por C99 e Metal UMA (Wave 2D-2) |
| `scar_qw4_cpu_bank_set_tag` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Setter/supersede O(1) de tag `ArtifactRing` C99 (`scar_qw4_engine_cpu.c` + `scar_qw4_agent.c` + Gate 33, Wave 2D-2) |
| `scar_qw4_metal_bank_set_tag` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Setter/supersede O(1) de tag `ArtifactRing` Metal (`scar_qw4_metal.mm` + `scar_qw4_agent.h` + Gate 27r, Wave 2D-2) |
| `scar_qw4_cuda_bank_set_tag` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Setter/supersede O(1) Zero-Sync de tag `ArtifactRing` CUDA (`scar_qw4_cuda.cu` + `scar_qw4_agent.h`, Wave 2D-2) |
| `SCAR_QW4_SPAN_ROLE_ARTIFACT` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Papel estrutural `2u` de span de ferramenta de arquivo/artefato (`scar_qw4_agent.h/.c` + Gate 33, Wave 2D-2) |
| `SCAR_QW4_SPAN_ROLE_DIAG` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Papel estrutural `3u` de span de ferramenta diagnóstica (`scar_qw4_agent.h/.c` + Gate 33, Wave 2D-2) |
| `SCAR_QW4_SPAN_ROLE_GOAL` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Papel estrutural `4u` de span `user[0]` para `GoalPin` (`scar_qw4_agent.h/.c` + Gate 33, Wave 2D-2) |
| `SCAR_QW4_SPAN_OPT_SPECIALIZE` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Flag `0x01u` habilitando classificação estrutural `ARTIFACT`/`DIAG` (`scar_qw4_agent.h/.c` + `serve` + Gate 33, Wave 2D-2) |
| `SCAR_QW4_SPAN_OPT_GOAL` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Flag `0x02u` habilitando emissão de span `GOAL` em `user[0]` (`scar_qw4_agent.h/.c` + `serve` + Gate 33, Wave 2D-2) |
| `scar_qw4_format_chat_prompt_spans_ex` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Formatador ChatML com correlação `tool_call_id`/`name` e emissão de `GOAL`/`ARTIFACT`/`DIAG` (`scar_qw4_agent.c` + `serve` + Gate 33, Wave 2D-2) |
| `scar_qw4_detect_recent_cycle` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Detector determinístico de período de ciclo `1..16` no anel circular `recent_tokens` + `loop_next_tok` (`C99` + `Metal` + `CUDA` + `scar_qw4_agent.h` + Gate 34, Wave 2D-3) |
| `scar_qw4_reactive_pen_f32` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Calculadora única de penalidade de repulsão reativa em ciclo (`C99` + `Metal` + `CUDA` + Gate 34, Wave 2D-3) |
| `scar_qw4_live_think_router_configure_brake` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Configurador de freio de orçamento `--think-budget` e ciclo circular `<think>` inclusive em `single` (`serve` + `infer` + Gate 34, Wave 2D-3) |
| `scar_qw4_live_think_router_check_brake` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Detector de disparo de freio `<think>` por orçamento ou ciclo (`serve` + `infer` + Gate 34, Wave 2D-3) |
| `SCAR_QW4_THINK_CLOSE_MAX_TOKS` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Teto canônico `16u` de tokens injetados ao fechar `</think>\n\n` (`scar_qw4_agent.h` + `serve` + `infer` + Gate 34, Wave 2D-3) |
| `scar_qw4_init_gpu_sample_params` | `native/include/scar_qw4_internal.h` | C11 / C++20 / CUDA | Construtor único de `ScarGpuQw4SampleParams` (incl. `auto_cap_gain` + detecção reativa de ciclo; `scar_qw4_metal.mm` + `scar_qw4_cuda.cu`, Wave 2D-3) |
| `scar_qw4_live_think_router_force_close_think` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Injetor determinístico de `</think>\n\n` (fallback `</think>`) com `max_emit_toks` + `batch_uscar_hits` + reset `recent_tokens` (`serve` + `infer` + Gate 34, Wave 2D-3) |
| `scar_qw4_hier_invalidate_bank_host` | `native/include/scar_qw4_internal.h` | C11 / C++20 | Invalidador O(1) de bolas `MasterCtrlRing` sobrepostas a um banco em `bank_clear_mask`/`bank_set_tag` (`C99` + `Metal UMA`, Wave 2D-4) |
| `scar_qw4_hier_seal_block_host` | `native/include/scar_qw4_internal.h` | C11 / C++20 | Selador exato FP64 de bloco 32-slots `MasterCtrlRing` com guarda `ring_fp16` (`scar_qw4_internal.h` + `C99`, Wave 2D-4) |
| `scar_qw4_hier_rebuild_all_host` | `native/include/scar_qw4_internal.h` | C11 / C++20 / CUDA | Reconstrutor lazy pós-`load_state` zerando resíduos `EPHEMERAL` e selando blocos cheios (`C99` + `Metal` + `CUDA`, Wave 2D-4) |
| `scar_qw4_calc_drain_ring_sizes` | `native/include/scar_qw4_internal.h` | C11 / C++20 / CUDA | Calculadora overflow-safe única de tamanho do anel drain `Biorth -> .uscar v2` (`C99` + `Metal` + `CUDA` + `scar_qw4_containers.c` + Gate 37, Wave 2E-2) |
| `scar_qw4_calc_work_sc_bytes` | `native/include/scar_qw4_internal.h` | C11 / C++20 / CUDA | Calculadora overflow-safe única de `d_work_sc` (incl. `s_attn_stash` + `surp_stash` + `d_L_h`; `Metal` + `CUDA`, Wave 2E-2) |
| `scar_qw4_populate_gpu_step_metrics` | `native/include/scar_qw4_internal.h` | C11 / C++20 / CUDA | Preenchedor único de `ScarQw4StepMetrics` a partir dos buffers de telemetria GPU (`Metal` + `CUDA`, Wave 2E-2) |
| `SCAR_QW4_MIN_PREFIX_STRIDE` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Piso canônico `16u` de stride para checkpoints intermediários `SCARQW4P` em disco (`scar_qw4_agent.c` + `scar_qw4_tool_common.h` + Gate 30, Wave 2F-1) |
| `SCAR_QW4_DEFAULT_PREFIX_STRIDE` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Stride padrão `4096u` de checkpoints intermediários `SCARQW4P` em disco (`scar_qw4_tool_common.h` + Gate 30, Wave 2F-1) |
| `scar_qw4_prefix_cache_set_stride` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Configurador fail-closed de stride disk-only em `ScarQw4PrefixCache` (`scar_qw4_agent.c` + `scar_qw4_tool_common.h` + Gate 30, Wave 2F-1) |
| `scar_qw4_tool_open_prefix_cache` | `native/tools/scar_qw4_tool_common.h` | C11 / C++20 | Abertura/anexação única de `ScarQw4PrefixCache` (RAM + disco `--state-dir` + stride) compartilhada por `scar-qw4-serve` e `scar-qw4-infer` (Wave 2F-1) |
| `scar_qw4_tool_sync_prefix_after_uscar` | `native/tools/scar_qw4_tool_common.h` | C11 / C++20 | Sincronização única pós-mutação `.uscar v2` (`purge` + `uscar_epoch` + `reset_engine_state` opcional) compartilhada por `scar-qw4-serve` e `scar-qw4-infer` (Wave 2G-2) |
| `scar_qw4_prefix_cache_put` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Inserção LRU RAM+disco `is_root=0` em `ScarQw4PrefixCache` (`scar_qw4_agent.c` + Gate 30) |
| `scar_qw4_cpu_uscar_remember_tokens` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Captura e gravação de cartucho `.uscar v2` C99 com zeroização `scar_secure_zero_mem` (`scar_qw4_engine_cpu.c` + `scar_qw4_agent.c` + Gate 30) |
| `scar_qw4_cpu_uscar_drain_biorth` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Drenagem Online RRR `Biorth -> .uscar v2` C99 (`scar_qw4_engine_cpu.c` + `scar_qw4_agent.c` + Gates 30/37) |
| `scar_qw4_cpu_uscar_get_stats` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Consulta de estatísticas `.uscar v2` C99 (`scar_qw4_engine_cpu.c` + `scar_qw4_agent.c` + Gates 30/37) |
| `scar_qw4_metal_uscar_remember_tokens` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Captura e gravação de cartucho `.uscar v2` Metal com zeroização `scar_secure_zero_mem` (`scar_qw4_metal.mm` + `scar_qw4_agent.h` + Gate 27p) |
| `scar_qw4_metal_uscar_drain_biorth` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Drenagem Online RRR `Biorth -> .uscar v2` Metal (`scar_qw4_metal.mm` + `scar_qw4_agent.h` + Gate 27p) |
| `scar_qw4_metal_uscar_get_stats` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Consulta de estatísticas `.uscar v2` Metal (`scar_qw4_metal.mm` + `scar_qw4_agent.h` + Gate 27p) |
| `scar_qw4_extract_bank_rvals` | `native/include/scar_qw4_internal.h` | C11 / C++20 / CUDA | Extração canônica de `brvals[SCAR_QW4_MAX_RING_BANKS]` para `scar_qw4_hier_rebuild_all_host` (`C99` + `Metal` + `CUDA` + Gate 37, Stage B-2) |
| `scar_qw4_uscar_refresh_hdr` | `native/include/scar_qw4_internal.h` | C11 / C++20 / CUDA | Atualização CRC32-verificada de `UScarHeaderV2` em `MAP_SHARED` (`scar_qw4_containers.c` + `Metal` + `CUDA`, Stage B-2) |
| `scar_qw4_uscar_plan_capture` | `native/include/scar_qw4_internal.h` | C11 / C++20 / CUDA | Planejador único de captura Online RRR `(r_use, max_obs, stride)` (`C99` + `Metal` + `CUDA`, Stage B-2) |
| `scar_qw4_uscar_mint_from_cap_rows` | `native/include/scar_qw4_internal.h` | C11 / C++20 / CUDA | Unpack + causal targets + `uscar_v2_mint_rrr_cartridge` + refresh + `scar_secure_zero_mem` (`scar_qw4_containers.c` + `Metal` + `CUDA`, Stage B-2) |
| `scar_qw4_unit_row_2e_knorm_f32` | `native/include/scar_qw4_internal.h` | C11 / C++20 | Normalização unitária `2^E` host retornando `knorm_u32` empacotado 32-bit sem clamp `FLT_MAX` (`scar_qw4_engine_cpu.c` + Gate 37, Wave 2H-1) |
| `scar_qw4_biorth_rebuild_ginv_all_host` | `native/include/scar_qw4_internal.h` | C11 / C++20 / CUDA | Reconstrutor único FP64 Cholesky de `sc_biorth_ginv` + `u_loo` pós-`load_state` (`scar_qw4_containers.c` + `C99` + `Metal` + `CUDA`, Wave 2H-1) |
| `scar_qw4_validate_spec_verify_args` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Validador fail-closed de `spec_verify_tokens` rejeitando `SKIP_READOUT` (`C99` + `Metal` + `CUDA` + Gate 38, Wave 2J-3) |
| `scar_qw4_spec_verify_seq_cb` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Verificador sequencial early-exit único (`C99` + `CUDA` + fallback `Metal`, Wave 2J-3) |
| `scar_qw4_cpu_spec_verify_tokens` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Verificação especulativa C99 (`engine_cpu.c` + `agent.c` + Gate 38, Wave 2J-3) |
| `scar_qw4_metal_spec_verify_tokens` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Verificação especulativa Zero-SCache-Clone Metal (`metal.mm` + `agent.h` + Gate 27ai, Wave 2J-3) |
| `scar_qw4_metal_set_readout_params` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Atualização readout-only `Tsallis-1.5`/vácuo/anti-loop em Metal (`metal.mm` + `agent.h` + Gate 27ai) |
| `ScarQw4TokenDrafter` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Índice rolling dual-hash `O(1)` (`768 KiB`) sem modelo draft (`agent.c` + `infer.c` + `serve.c` + Gates 38/27ai, Wave 2J-3) |
| `ScarQw4SpecStats` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Telemetria especulativa (`agent.c` + `infer.c` + Gates 38/27ai, Wave 2J-3) |
| `scar_qw4_token_drafter_create` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Alocador `768 KiB` `ScarQw4TokenDrafter` (`agent.c` + `infer.c` + `serve.c` + Gates 38/27ai, Wave 2J-3) |
| `scar_qw4_token_drafter_destroy` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Liberador `ScarQw4TokenDrafter` (`agent.c` + `infer.c` + `serve.c` + Gates 38/27ai, Wave 2J-3) |
| `scar_qw4_token_drafter_reset` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Reset `O(1)` de `ScarQw4TokenDrafter` (`agent.c` + `serve.c` + Gate 38, Wave 2J-3) |
| `scar_qw4_token_drafter_push` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Inserção `O(1)` 2-gram+4-gram (`agent.c` + `infer.c` + `serve.c` + Gates 38/27ai, Wave 2J-3) |
| `scar_qw4_token_drafter_push_batch` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Seed em lote de `ScarQw4TokenDrafter` (`agent.c` + `infer.c` + `serve.c` + Gates 38/27ai, Wave 2J-3) |
| `scar_qw4_token_drafter_propose` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Proposta determinística de continuações (`agent.c` + Gate 38, Wave 2J-3) |
| `scar_qw4_live_think_router_step_spec` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Passo especulativo router-safe com dry-run de bancos/freio (`agent.c` + `infer.c` + `serve.c` + Gates 38/27ai, Wave 2J-3) |

### Estado 2 — Uso Único (`<= 1` uso direto ou `1` TU local, Alvo de Promoção Definido)
| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `scar_qw4_cpu_set_readout_params` | `native/include/scar_qw4_engine.h` | Já na C ABI pública (`scar_qw4_engine.h`; ligado via `scar_qw4_agent.c`, promover no 2º chamador direto) |
| `scar_qw4_metal_save_state_file` | `native/include/scar_qw4_engine.h` | Já na C ABI pública (`scar_qw4_engine.h`; ligado via `scar_qw4_agent.h`, promover no 2º chamador direto) |
| `scar_qw4_metal_load_state_file` | `native/include/scar_qw4_engine.h` | Já na C ABI pública (`scar_qw4_engine.h`; ligado via `scar_qw4_agent.h`, promover no 2º chamador direto) |
| `scar_qw4_prefix_cache_clear` | `native/include/scar_qw4_agent.h` | Já na C ABI pública (`scar_qw4_agent.h`; wrapper sobre `scar_qw4_prefix_cache_purge`) |
| `scar_qw4_prefix_cache_bump_uscar_epoch` | `native/include/scar_qw4_agent.h` | Já na C ABI pública (`scar_qw4_agent.h`; wrapper GDPR sobre `scar_qw4_prefix_cache_purge`, testado em Gate 30) |
| `scar_qw4_validate_step_flags` | `native/include/scar_qw4_engine.h` | Já em `scar_qw4_engine.h` (wrapper `K=1` sobre `scar_qw4_validate_step_flags_ex`, Wave 2D-0) |
| `scar_qw4_validate_prefill_args` | `native/include/scar_qw4_engine.h` | Já em `scar_qw4_engine.h` (wrapper `K=1` sobre `scar_qw4_validate_prefill_args_ex`, Wave 2D-0) |
| `SCAR_QW4_DISK_PREFIX_CACHE_MAX_MB` | `native/include/scar_qw4_agent.h` | Já em `scar_qw4_agent.h` (teto CLI `16384u` MiB para `--disk-cache-mb` em `scar_qw4_tool_common.h`) |
| `scar_qw4_think_route_probe_cb` | `native/include/scar_qw4_agent.h` | Já em `scar_qw4_agent.h` (callback probe 1× de `scar_qw4_live_think_router_advance`, Wave 2D-1) |
| `scar_qw4_scache_swap_slot_host` | `native/include/scar_qw4_internal.h` | Já em `scar_qw4_internal.h` (swap in-place FP32/FP16 + aux de dois slots `ScarRingBank`, `1×` em `scar_qw4_scache_reverse_range_host`, Wave 2D-2) |
| `scar_qw4_state_v2_flags_from_cfg` | `native/include/scar_qw4_internal.h` | Já em `scar_qw4_internal.h` (derivador `1×` em `scar_qw4_state_bind_init_common`, Wave 2D-2) |
| `SCAR_QW4_PREFIX_CACHE_MAX_MB` | `native/include/scar_qw4_agent.h` | Já em `scar_qw4_agent.h` (teto CLI `4096u` MiB para `--cache-mb` em `scar_qw4_serve.c`, Wave 2F-1) |

### Estado 3 — Dívida DRY Aberta
- **0 itens.**
