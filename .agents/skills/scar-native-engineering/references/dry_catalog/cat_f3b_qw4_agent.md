# Categoria F3b — Camada Agêntica Qwen4-SCache (`scar_qw4_agent.h`), CLI Comum (`scar_qw4_tool_common.h`) & Conversor (`scar_qw4_convert.c`)

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `F3b`** · **`87` Estado 1 + `16` Estado 2 = `103` símbolos (`0` Estado 3)**

## Categoria F3b — Camada Agêntica Qwen4-SCache (`scar_qw4_agent.h`), CLI Comum (`scar_qw4_tool_common.h`) & Conversor (`scar_qw4_convert.c`)

### Estado 1 — Canônico Compartilhado (Reuso Obrigatório, Zero Bypass)
| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `ScarQw4BackendOps` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Vtable backend-agnóstica C99/Metal/CUDA (incl. `collect_calib_stats`) para ferramentas, servidor HTTP e benchmarks agênticos |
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
| `scar_qw4_tool_open_engine` | `native/tools/scar_qw4_tool_common.h` | C11 / C++20 | Abertura backend-agnóstica (Metal/CUDA/C99 + vtable `ScarQw4BackendOps` + `--load-state`) compartilhada por `scar-qw4-infer` e `scar-qw4-serve` |
| `scar_qw4_tool_close_engine` | `native/tools/scar_qw4_tool_common.h` | C11 / C++20 | Fechamento seguro de `ScarQw4ToolEngine` compartilhado por `scar-qw4-infer` e `scar-qw4-serve` |
| `scar_qw4_tool_build_mini_fixture` | `native/tools/scar_qw4_tool_common.h` | C11 / C++20 | Construtor único de fixture sintético `SCARQW41` + `SCARBPE1` + `.uscar v2` compartilhado por `scar-qw4-infer` e `scar-qw4-serve` |
| `SCAR_QW4_DISK_PREFIX_CACHE_MAX_ENTRIES` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Teto canônico `64u` de entradas persistentes `SCARQW4P v1` em `--state-dir` (`scar_qw4_agent.h` + `.c` + `scar_qw4_tool_common.h`) |
| `scar_qw4_prefix_cache_attach_disk_dir` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Anexação `dir_fd` `O_DIRECTORY\|O_NOFOLLOW` + scan leve + auto-unlink GDPR de `--state-dir` (`scar_qw4_agent.c` + `scar_qw4_serve.c` + Gate 30) |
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
| `scar_qw4_cache_capture_post_turn` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Captura pós-geração fechada de turno (`[gen_tail, <\|im_end\|>\n]`, `0.0-ULP`) pós-flush HTTP/SSE (`scar_qw4_agent.c` + Gate 30, Wave B3) |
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
| `SCAR_QW4_SPAN_ROLE_ARTIFACT` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Papel estrutural `2u` de span de ferramenta de arquivo/artefato (`scar_qw4_agent.h/.c` + Gate 33, Wave 2D-2) |
| `SCAR_QW4_SPAN_ROLE_DIAG` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Papel estrutural `3u` de span de ferramenta diagnóstica (`scar_qw4_agent.h/.c` + Gate 33, Wave 2D-2) |
| `SCAR_QW4_SPAN_ROLE_GOAL` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Papel estrutural `4u` de span `user[0]` para `GoalPin` (`scar_qw4_agent.h/.c` + Gate 33, Wave 2D-2) |
| `SCAR_QW4_SPAN_OPT_SPECIALIZE` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Flag `0x01u` habilitando classificação estrutural `ARTIFACT`/`DIAG` (`scar_qw4_agent.h/.c` + `serve` + Gate 33, Wave 2D-2) |
| `SCAR_QW4_SPAN_OPT_GOAL` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Flag `0x02u` habilitando emissão de span `GOAL` em `user[0]` (`scar_qw4_agent.h/.c` + `serve` + Gate 33, Wave 2D-2) |
| `scar_qw4_format_chat_prompt_spans_ex` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Formatador ChatML com correlação `tool_call_id`/`name` e emissão de `GOAL`/`ARTIFACT`/`DIAG` (`scar_qw4_agent.c` + `serve` + Gate 33, Wave 2D-2) |
| `scar_qw4_live_think_router_configure_brake` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Configurador de freio de orçamento `--think-budget` e ciclo circular `<think>` inclusive em `single` (`serve` + `infer` + Gate 34, Wave 2D-3) |
| `scar_qw4_live_think_router_check_brake` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Detector de disparo de freio `<think>` por orçamento ou ciclo (`serve` + `infer` + Gate 34, Wave 2D-3) |
| `SCAR_QW4_THINK_CLOSE_MAX_TOKS` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Teto canônico `16u` de tokens injetados ao fechar `</think>\n\n` (`scar_qw4_agent.h` + `serve` + `infer` + Gate 34, Wave 2D-3) |
| `scar_qw4_live_think_router_force_close_think` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Injetor determinístico de `</think>\n\n` (fallback `</think>`) com `max_emit_toks` + `batch_uscar_hits` + reset `recent_tokens` (`serve` + `infer` + Gate 34, Wave 2D-3) |
| `SCAR_QW4_MIN_PREFIX_STRIDE` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Piso canônico `16u` de stride para checkpoints intermediários `SCARQW4P` em disco (`scar_qw4_agent.c` + `scar_qw4_tool_common.h` + Gate 30, Wave 2F-1) |
| `SCAR_QW4_DEFAULT_PREFIX_STRIDE` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Stride padrão `4096u` de checkpoints intermediários `SCARQW4P` em disco (`scar_qw4_tool_common.h` + Gate 30, Wave 2F-1) |
| `scar_qw4_prefix_cache_set_stride` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Configurador fail-closed de stride disk-only em `ScarQw4PrefixCache` (`scar_qw4_agent.c` + `scar_qw4_tool_common.h` + Gate 30, Wave 2F-1) |
| `scar_qw4_tool_open_prefix_cache` | `native/tools/scar_qw4_tool_common.h` | C11 / C++20 | Abertura/anexação única de `ScarQw4PrefixCache` (RAM + disco `--state-dir` + stride) compartilhada por `scar-qw4-serve` e `scar-qw4-infer` (Wave 2F-1) |
| `scar_qw4_tool_sync_prefix_after_uscar` | `native/tools/scar_qw4_tool_common.h` | C11 / C++20 | Sincronização única pós-mutação `.uscar v2` (`purge` + `uscar_epoch` + `reset_engine_state` opcional) compartilhada por `scar-qw4-serve` e `scar-qw4-infer` (Wave 2G-2) |
| `scar_qw4_prefix_cache_put` | `native/include/scar_qw4_agent.h` | C11 / C++20 | Inserção LRU RAM+disco `is_root=0` em `ScarQw4PrefixCache` (`scar_qw4_agent.c` + Gate 30) |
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
| `scar_qw4_prefix_cache_clear` | `native/include/scar_qw4_agent.h` | Já na C ABI pública (`scar_qw4_agent.h`; wrapper sobre `scar_qw4_prefix_cache_purge`) |
| `scar_qw4_prefix_cache_bump_uscar_epoch` | `native/include/scar_qw4_agent.h` | Já na C ABI pública (`scar_qw4_agent.h`; wrapper GDPR sobre `scar_qw4_prefix_cache_purge`, testado em Gate 30) |
| `SCAR_QW4_DISK_PREFIX_CACHE_MAX_MB` | `native/include/scar_qw4_agent.h` | Já em `scar_qw4_agent.h` (teto CLI `16384u` MiB para `--disk-cache-mb` em `scar_qw4_tool_common.h`) |
| `scar_qw4_think_route_probe_cb` | `native/include/scar_qw4_agent.h` | Já em `scar_qw4_agent.h` (callback probe 1× de `scar_qw4_live_think_router_advance`, Wave 2D-1) |
| `SCAR_QW4_PREFIX_CACHE_MAX_MB` | `native/include/scar_qw4_agent.h` | Já em `scar_qw4_agent.h` (teto CLI `4096u` MiB para `--cache-mb` em `scar_qw4_serve.c`, Wave 2F-1) |
| `qw4_resolve_hot_d4_count` | `native/tools/scar_qw4_convert.c` | `native/include/scar_qw4_internal.h` (resolvedor único de contagem `hot-d4` por camada MoE, `2×` local em `scar_qw4_convert.c`, Wave 2J-4) |
| `qw4_sc2d_blob_matches_cfg` | `native/tools/scar_qw4_convert.c` | `native/include/scar_qw4_internal.h` (predicado de reuso `0.0-ULP` verbatim de blob `SC2DSCAR v2` com checagem `(exp_rows, exp_cols)`, `4×` local em `scar_qw4_convert.c`, Wave 2J-4) |
| `qw4_calib_layer_has_emp_gu` | `native/tools/scar_qw4_convert.c` | `native/include/scar_qw4_internal.h` (predicado de canal empírico ativo `> 1e-12f` evitando carga inútil de normas/gate em `scar_qw4_convert.c`, `2×` local, Wave 2J-4) |
| `qw4_compute_expert_dn_col_rms` | `native/tools/scar_qw4_convert.c` | `native/include/scar_qw4_internal.h` (estimador determinístico `Noble-8 QMC` de RMS de saída da porta $C^1$ sem penhasco `0 -> 1` em canais mortos, local em `scar_qw4_convert.c`, Wave 2J-4) |
| `qw4_prepare_layer_moe_calib` | `native/tools/scar_qw4_convert.c` | `native/include/scar_qw4_internal.h` (preparador unificado de `gu_col_rms` + ranking `hot-d4` + `moe_gate` compartilhado por `--model-dir` e `--from-qw4`, `2×` local em `scar_qw4_convert.c`, Wave 2J-4) |
| `qw4_encode_routed_expert_pair_f32` | `native/tools/scar_qw4_convert.c` | `native/include/scar_qw4_internal.h` (codificador único `gate_up + down` com calibração `Noble-8 QMC` e promoção `hot-d4` compartilhado por 2D/3D/`--from-qw4`, `2×` local em `scar_qw4_convert.c`, Wave 2J-4) |
| `qw4_open_calib_stats_checked` | `native/tools/scar_qw4_convert.c` | `native/include/scar_qw4_internal.h` (leitor Law-1 fail-closed de `.qw4cal` validando `(num_layers, d_model, num_experts)` contra o modelo alvo, `2×` local em `scar_qw4_convert.c`, Wave 2J-4) |
| `qw4_validate_transcode_tensor_desc` | `native/tools/scar_qw4_convert.c` | `native/include/scar_qw4_internal.h` (validador Law-1 de `ScarQw4TensorDesc` em `--from-qw4`: `tensor_id`, whitelist root/layer `sub_id`, `aux0==0`, `kind` e geometria exata `(D,V,E)`, local em `scar_qw4_convert.c`, Wave 2J-4) |
| `qw4_sub_to_sc2d_role` | `native/tools/scar_qw4_convert.c` | `native/include/scar_qw4_internal.h` (mapeador único `ScarQw4SubId -> Qw4Sc2dRole` compartilhado por `qw4_classify_tensor` `13×` e `qw4_transcode_from_qw4`, `14×` local em `scar_qw4_convert.c`, Wave 2J-4 R2) |
| `qw4_validate_shared_expert_proj_dims` | `native/tools/scar_qw4_convert.c` | `native/include/scar_qw4_internal.h` (validador único `[sh_inter, D]`/`[D, sh_inter]` das 3 projeções `shared_expert` compartilhado por `--model-dir` e `--from-qw4`, `2×` local em `scar_qw4_convert.c`, Wave 2J-4 R2) |
| `qw4_pack_and_append_moe_slab` | `native/tools/scar_qw4_convert.c` | `native/include/scar_qw4_internal.h` (empacotador e escritor único de `LayerMoESlab` compartilhado por `--model-dir` e `--from-qw4`, `2×` local em `scar_qw4_convert.c`, Wave 2J-4 R2) |

### Estado 3 — Dívida DRY Aberta
- **0 itens.**
