# Catálogo DRY — PoC Qwen4 (Paper 2b) — `scar_qw4_agent.h` & `scar_qw4_tool_common.h`

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `POC7`** · **`140` Estado 1 + `5` Estado 2 = `145` símbolos (`0` Estado 3)**

### Estado 1 — Canônico Compartilhado (`>= 2` usos ativos)

| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `scar_qw4_backend_init_cuda` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++/CUDA | Inicializador de vtable `ScarQw4BackendOps` para `ScarQw4CudaEngine` |
| `ScarQw4BackendOps` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Vtable backend-agnóstica C99/Metal/CUDA (incl. `collect_calib_stats`) para ferramentas, servidor HTTP e benchmarks agênticos |
| `scar_qw4_backend_init_cpu` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Inicializador de `ScarQw4BackendOps` sobre `ScarQw4CpuEngine` |
| `scar_qw4_backend_init_metal` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Inicializador inline de `ScarQw4BackendOps` sobre `ScarQw4MetalEngine` |
| `ScarQw4PrefixCache` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Cache LRU em RAM de snapshots `SCARQW4S` com teto duplo (`max_entries` + `max_total_bytes`) e epoch GDPR |
| `scar_qw4_prefix_cache_create` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Criador fail-closed de `ScarQw4PrefixCache` |
| `scar_qw4_prefix_cache_destroy` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Destruidor sem vazamentos de `ScarQw4PrefixCache` |
| `scar_qw4_prefix_cache_find_longest` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Busca de maior prefixo estrito `m < n` com `memcmp` exato |
| `scar_qw4_cached_prefill` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Pipeline único de prefill com restauração de prefixo `SCARQW4S` + anti-loop só-geração |
| `scar_qw4_is_stop_token` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Predicado único de token de parada (`eos_id`, `<\|im_end\|>`, `<\|endoftext\|>`, sempre após `is_vacuum`) |
| `scar_qw4_chat_request_free` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Liberação segura de `ScarQw4ChatRequest` |
| `scar_qw4_parsed_output_free` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Liberação segura de `ScarQw4ParsedOutput` |
| `scar_qw4_parse_chat_request_json` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Parser OpenAI `/v1/chat/completions` sobre `ScarJsonCursor` rejeitando `n != 1` e `logprobs: true` |
| `scar_qw4_format_chat_prompt` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Formatador Qwen4 ChatML + `<tools>` + `<tool_response>` com fronteira `sys_prefix_bytes` |
| `scar_qw4_parse_assistant_output` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Wrapper de conveniência (`tools_raw_json_opt = NULL, allow_tool_calls = 1`) sobre `scar_qw4_parse_assistant_output_opts` |
| `scar_qw4_stream_decoder_init` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Inicializador do decodificador incremental UTF-8 4-bytes + holdback de tags SSE |
| `scar_qw4_stream_decoder_feed` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Alimentador incremental UTF-8/tags SSE |
| `scar_qw4_stream_decoder_finish` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Flush final com `U+FFFD` para UTF-8 truncado em EOS |
| `scar_qw4_map_temp_to_tsallis_inv_temp` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Mapeamento soberano `temperature >= 0 -> inv_temp > 0` finito `Tsallis-1.5` (zero `argmax`) |
| `scar_qw4_tool_opts_init` | `native/tools/poc/scar_qw4_tool_common.h` | C/C++ | Inicializador comum de `ScarQw4ToolOpts` |
| `scar_qw4_tool_parse_common_opt` | `native/tools/poc/scar_qw4_tool_common.h` | C/C++ | Parser CLI comum Law-10 (`--model/--engram/--bpe/--uscar/--load-state/--save-state/--ring-len/--temp/...`) |
| `scar_qw4_tool_print_common_opts` | `native/tools/poc/scar_qw4_tool_common.h` | C/C++ | Impressor único de `--help` para as 35 flags comuns |
| `ScarQw4SelfTestEnvGuard` | `native/tools/poc/scar_qw4_tool_common.h` | C/C++ | Guarda RAII-like de isolamento das 6 env vars `SCAR_METAL_*` nos `--self-test` (`scar-qw4-infer` + `scar-qw4-serve`) |
| `scar_qw4_tool_selftest_env_clear` | `native/tools/poc/scar_qw4_tool_common.h` | C/C++ | Salva e limpa `SCAR_METAL_MOE_*` e `SCAR_METAL_PREFILL_SUPER_BATCH` antes do `--self-test` |
| `scar_qw4_tool_selftest_env_restore` | `native/tools/poc/scar_qw4_tool_common.h` | C/C++ | Restaura env vars salvas em `ScarQw4SelfTestEnvGuard` após o `--self-test` |
| `ScarQw4PreparedChatPrompt` | `native/tools/poc/scar_qw4_tool_common.h` | C/C++ | Buffer unificado de prompt ChatML + tokens BPE + rotas/tags `ScarRingBank` (`serve` + `agent_gates`) |
| `scar_qw4_tool_prepared_chat_prompt_free` | `native/tools/poc/scar_qw4_tool_common.h` | C/C++ | Liberador seguro de `ScarQw4PreparedChatPrompt` |
| `scar_qw4_tool_prepare_chat_prompt` | `native/tools/poc/scar_qw4_tool_common.h` | C/C++ | Pipeline único ChatML -> BPE -> spans -> rotas/tags `ScarRingBank` (`serve` + `agent_gates`) |
| `ScarQw4ToolGenParams` | `native/tools/poc/scar_qw4_tool_common.h` | C/C++ | Parâmetros do loop de geração soberano (`infer`, `agent_gates` e `serve`) |
| `ScarQw4ToolGenStats` | `native/tools/poc/scar_qw4_tool_common.h` | C/C++ | Telemetria de geração (`gen_tokens`, `stepped_gen`, `stop_token_hit`, `m8`, `vacuum_hit`, `max_delta_bytes`, `spec_stats`, `uscar_hits`) |
| `scar_qw4_tool_generate_loop` | `native/tools/poc/scar_qw4_tool_common.h` | C/C++ | Loop soberano único Law-9 vácuo + `ThinkRing` + `spec_verify` + freio `<think>` + `stop_flag_opt` compartilhado por `infer`, `agent_gates` e `serve` |
| `ScarQw4ToolPrefillRrrCtx` | `native/tools/poc/scar_qw4_tool_common.h` | C/C++ | Contexto compartilhado de hook mid-prefill `--auto-rrr` (`scar-qw4-infer`, `scar_qw4_agent_gates.c` e `scar-qw4-serve`) |
| `scar_qw4_tool_prefill_rrr_hook` | `native/tools/poc/scar_qw4_tool_common.h` | C/C++ | Callback de drenagem Biorth -> `.uscar v2` em passos de `2048` tokens durante prefill roteado |
| `scar_qw4_tool_create_ephemeral_uscar_for_model` | `native/tools/poc/scar_qw4_tool_common.h` | C/C++ | Criador isolado `O_EXCL` de `.uscar v2` efêmero `32x8` (`top_m` promovido para `6` no 1º dreno) para `--agent-gates --auto-rrr` |
| `ScarQw4AgentGatesOpts` | `native/tools/poc/scar_qw4_tool_common.h` | C/C++ | Opções da suíte nativa `scar-qw4-infer --agent-gates` (incl. `auto_rrr_drain`) |
| `scar_qw4_agent_gates_selector_valid` | `native/tools/poc/scar_qw4_tool_common.h` | C/C++ | Validador fail-closed pré-abertura do seletor `--agent-gates` (`core\|long\|all\|G01..G10`) |
| `scar_qw4_run_agent_gates` | `native/tools/poc/scar_qw4_tool_common.h` | C/C++ | Executor backend-agnóstico dos 10 Gates de Inteligência Agêntica (`G01..G10`) |
| `scar_qw4_agent_gates_selftest` | `native/tools/poc/scar_qw4_tool_common.h` | C/C++ | Self-test determinístico de rubricas + fixture `agent-pro` dos Gates Agênticos |
| `scar_qw4_tool_open_engine` | `native/tools/poc/scar_qw4_tool_common.h` | C/C++ | Abertura backend-agnóstica |
| `scar_qw4_tool_close_engine` | `native/tools/poc/scar_qw4_tool_common.h` | C/C++ | Fechamento seguro de `ScarQw4ToolEngine` |
| `scar_qw4_tool_build_mini_fixture` | `native/tools/poc/scar_qw4_tool_common.h` | C/C++ | Construtor único de fixture sintético `SCARQW41` + `SCARBPE1` + `.uscar v2` |
| `SCAR_QW4_DISK_PREFIX_CACHE_MAX_ENTRIES` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Teto canônico `64u` de entradas persistentes `SCARQW4P v1` em `--state-dir` |
| `scar_qw4_prefix_cache_attach_disk_dir_pinned` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Anexação `dir_fd` `O_DIRECTORY\|O_NOFOLLOW` de `--state-dir` com verificação contínua `(st_dev, st_ino)` contra `pinned_dir_fd_opt` |
| `scar_qw4_prefix_cache_attach_disk_dir` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Anexação `dir_fd` `O_DIRECTORY\|O_NOFOLLOW` + scan leve + auto-unlink GDPR de `--state-dir` |
| `scar_qw4_prefix_cache_purge` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Purga completa com zeroização RAM + `unlinkat()` de `.qw4pfx` em disco + atualização de `uscar_fingerprint` |
| `scar_qw4_prefix_cache_get_stats` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Consulta de estatísticas híbridas RAM + disco de `ScarQw4PrefixCache` |
| `ScarQw4ToolChoiceMode` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Enum canônico de modo `tool_choice` (`AUTO`/`NONE`/`REQUIRED`/`NAMED`, zero logit masking) |
| `scar_qw4_parse_uscar_wipe_request_json` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Parser estrito allowlist de `POST /v1/scar/uscar/wipe` (`0xHEX` ou `u64 > 0`) |
| `scar_qw4_parse_assistant_output_opts` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Parser de saída assistente com controle `allow_tool_calls` para `tool_choice: "none"` |
| `scar_qw4_stream_decoder_init_ex` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Inicializador SSE com `ignore_tool_calls` para paridade com `tool_choice: "none"` |
| `ScarQw4UsageMetrics` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Struct de telemetria unificada `/v1/chat/completions` incl. `uscar_hits` |
| `scar_qw4_build_chat_response_json_ex` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Serializador JSON OpenAI com `ScarQw4UsageMetrics` + `uscar_hits` |
| `scar_qw4_format_chat_prompt_ex` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Formatador ChatML Qwen4 estendido expondo `out_sys_prefix_bytes_opt` + `out_turn_prefix_bytes_opt` e alinhamento `<think>\n\n</think>\n\n` |
| `scar_qw4_resolve_prefix_token_len` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Resolvedor $\mathcal{O}(n)$ sem reconstrução de HT BPE com verificação de barreira especial + fallback exato `memcmp` |
| `scar_qw4_cached_prefill_ex` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Prefill cacheado com checkpoint BPE-invariante `save_prefix_len_opt` e tag `is_root` em `sys_prefix` |
| `SCAR_QW4_AGENT_MAX_STRBUF` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Teto `16 MiB` de buffer de string ChatML/SSE |
| `SCAR_QW4_AGENT_DEFAULT_MAX_TOKENS` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Teto padrão `2048u` de tokens gerados por turno agêntico quando `max_tokens` é omitido |
| `SCAR_QW4_POST_TURN_RECONCILE_MAX_TOKENS` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Teto `2560u` de reconciliação pós-turno Regime B (cobrindo turno completo `2048` + `<\|im_end\|>\n`) |
| `scar_qw4_cache_capture_post_turn_ex` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Captura exata Regime A/B (`0.0-ULP` + `tool_calls` + `enable_thinking` + sem poluir hits) |
| `ScarQw4UscarRememberRequest` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Struct de `POST /v1/scar/uscar/remember` |
| `scar_qw4_uscar_remember_request_free` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Liberação com zeroização segura de `ScarQw4UscarRememberRequest` |
| `scar_qw4_parse_uscar_remember_request_json` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Parser estrito allowlist de `/v1/scar/uscar/remember` rejeitando namespace auto-RRR |
| `SCAR_QW4_USCAR_REMEMBER_MAX_BODY_BYTES` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Teto `65536u` de corpo JSON `/v1/scar/uscar/remember` |
| `SCAR_QW4_ADMIN_SMALL_MAX_BODY_BYTES` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Teto `4096u` de corpo JSON admin wipe/cache-clear |
| `scar_qw4_build_sse_chunk_json` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Serializador de chunk SSE OpenAI |
| `scar_qw4_build_sse_usage_chunk_json` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Serializador de chunk final SSE `stream_options.include_usage` (`"choices":[]` + `ScarQw4UsageMetrics`) |
| `SCAR_QW4_SPAN_ROLE_TOOL` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Papel estrutural `1u` de span `role=="tool"` em `ScarQw4PromptSpan` |
| `ScarQw4PromptSpan` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Span estrutural imune a injeção `{byte_lo, byte_hi, span_role, tag}` |
| `scar_qw4_prefix_cache_put_routed` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Inserção LRU RAM+disco em `ScarQw4PrefixCache` chaveada por `(tokens, route_ids_opt, route_tags_opt)` |
| `scar_qw4_prefix_cache_find_longest_routed` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Busca de maior prefixo estrito `memcmp` em `(tokens, route_ids_opt, route_tags_opt)` |
| `ScarQw4PrefillStrideHookFn` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Tipo de callback opcional invocado a cada `hook_stride` tokens dentro de `scar_qw4_cached_prefill_routed_ex` |
| `scar_qw4_cached_prefill_routed_ex` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Pipeline único de prefill roteado + `SCARQW4P v1/v2/v3` + hook opcional por stride (`--auto-rrr` mid-prefill antes do snapshot) |
| `scar_qw4_cached_prefill_routed` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Wrapper delegando a `scar_qw4_cached_prefill_routed_ex(..., 0u, NULL, NULL, out_res)` |
| `scar_qw4_cache_capture_post_turn_routed` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Captura pós-turno `0.0-ULP` com `(route_ids_opt, route_tags_opt)`, `pre_capture_hook_opt` (`--auto-rrr` pré-snapshot) e desvio obrigatório a Regime B quando `live_think_touched != 0` |
| `scar_qw4_map_spans_to_token_routes` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Mapeador $\mathcal{O}(n)$ fail-closed de `ScarQw4PromptSpan` para `route_ids[]` + `out_route_tags_opt[]` (`CLEAR_BEFORE`/`SUPERSEDE_BEFORE` + teto `GOAL`) |
| `ScarQw4LiveThinkRouter` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Roteador 2-fases zero-lag one-shot de `ThinkRing` ao vivo (multi-tag safe) |
| `scar_qw4_live_think_router_init` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Inicializador padrão (`starts_in_think=0`) de `ScarQw4LiveThinkRouter` |
| `scar_qw4_think_route_probe_cb` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Callback probe de emissão visível (`scar_qw4_live_think_router_advance` + `scar_qw4_agent_gates.c`) |
| `scar_qw4_live_think_router_advance` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Avanço por token de `ScarQw4LiveThinkRouter` com sinalização `clear_recent_around_step` em `</think>` |
| `scar_qw4_live_think_router_step_token` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Passo roteado com limpeza pré/pós `recent_tokens` em `</think>` |
| `scar_qw4_live_think_router_wipe_ephemeral` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Limpeza condicional idempotente de `ThinkRing` efêmero |
| `SCAR_QW4_SPAN_ROLE_ARTIFACT` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Papel estrutural `2u` de span de ferramenta de arquivo/artefato |
| `SCAR_QW4_SPAN_ROLE_DIAG` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Papel estrutural `3u` de span de ferramenta diagnóstica |
| `SCAR_QW4_SPAN_ROLE_GOAL` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Papel estrutural `4u` de span `user[0]` para `GoalPin` |
| `SCAR_QW4_SPAN_OPT_SPECIALIZE` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Flag `0x01u` habilitando classificação estrutural `ARTIFACT`/`DIAG` |
| `SCAR_QW4_SPAN_OPT_GOAL` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Flag `0x02u` habilitando emissão de span `GOAL` em `user[0]` |
| `scar_qw4_format_chat_prompt_spans_ex` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Formatador ChatML com correlação `tool_call_id`/`name` e emissão de `GOAL`/`ARTIFACT`/`DIAG` |
| `scar_qw4_live_think_router_configure_brake` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Configurador de freio de orçamento `--think-budget` e ciclo circular `<think>` inclusive em `single` |
| `scar_qw4_live_think_router_check_brake` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Detector de disparo de freio `<think>` por orçamento ou ciclo |
| `SCAR_QW4_THINK_OPEN_TAG` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Delimitador canônico `"<think>"` |
| `SCAR_QW4_THINK_OPEN_TAG_LEN` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Comprimento estático `7u` de `SCAR_QW4_THINK_OPEN_TAG` |
| `SCAR_QW4_THINK_CLOSE_TAG` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Delimitador canônico `"</think>"` |
| `SCAR_QW4_THINK_CLOSE_TAG_LEN` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Comprimento estático `8u` de `SCAR_QW4_THINK_CLOSE_TAG` |
| `SCAR_QW4_THINK_CLOSE_MAX_TOKS` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Teto canônico `16u` de tokens injetados ao fechar `</think>\n\n` |
| `SCAR_QW4_THINK_GRACE_MIN_BUDGET` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Orçamento mínimo `64u` para ativar janela suave pré-teto de fechamento em fronteira de cláusula `<think>` |
| `SCAR_QW4_THINK_GRACE_MAX_TOKS` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Teto `48u` tokens da janela suave pré-teto em fronteira de cláusula `<think>` |
| `scar_qw4_tok_ends_clause` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Detector de fronteira de cláusula UTF-8 (`\n`, `.`/`?`/`!` seguido de fim/espaço/fechamento, sem falso positivo em decimais `3.14`) |
| `scar_qw4_live_think_router_lock_closed` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Transição única de travamento (`sdec` reset + `think_closed = think_brake_fired = 1`) em `force_close_think` |
| `scar_qw4_live_think_router_force_close_think` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Injetor determinístico de `</think>\n\n` (fallback `</think>`) com `max_emit_toks` + `batch_uscar_hits` + reset `recent_tokens` |
| `SCAR_QW4_MIN_PREFIX_STRIDE` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Piso canônico `16u` de stride para checkpoints intermediários `SCARQW4P` em disco |
| `SCAR_QW4_DEFAULT_PREFIX_STRIDE` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Stride padrão `4096u` de checkpoints intermediários `SCARQW4P` em disco |
| `scar_qw4_prefix_cache_set_stride` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Configurador fail-closed de stride disk-only em `ScarQw4PrefixCache` |
| `scar_qw4_tool_open_prefix_cache` | `native/tools/poc/scar_qw4_tool_common.h` | C/C++ | Abertura/anexação única de `ScarQw4PrefixCache` (RAM + disco `--state-dir` + stride) |
| `scar_qw4_tool_read_model_d_model` | `native/tools/poc/scar_qw4_tool_common.h` | C/C++ | Leitor/validador fail-closed único de header `SCARQW41` retornando `d_model` (compartilhado por `--uscar-create` e `.uscar v2` efêmero) |
| `scar_qw4_tool_effective_ring_len` | `native/tools/poc/scar_qw4_tool_common.h` | C/C++ | Resolvedor único de `ring_len` efetivo CLI (`512u` single / `1280u` multi-banco aditivo / preservação de override explícito) |
| `scar_qw4_tool_sync_prefix_after_uscar` | `native/tools/poc/scar_qw4_tool_common.h` | C/C++ | Sincronização única pós-mutação `.uscar v2` (`purge` + `uscar_epoch` + `reset_engine_state` opcional) |
| `scar_qw4_tool_run_auto_rrr_drain` | `native/tools/poc/scar_qw4_tool_common.h` | C/C++ | Orquestrador fail-closed único de dreno `--auto-rrr` (`Biorth -> .uscar v2`) + sincronização de `ScarQw4PrefixCache` (compartilhado por `scar_qw4_infer.c` e `scar_qw4_serve.c`) |
| `SCAR_QW4_DEFAULT_SERVE_THINK_BUDGET` | `native/tools/poc/scar_qw4_tool_common.h` | C/C++ | Orçamento padrão `1536u` tokens de `<think>` em `scar-qw4-serve` (compartilhado por `scar_qw4_tool_print_common_opts` e `scar_qw4_serve.c`) |
| `scar_qw4_effective_think_budget` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Resolvedor único de orçamento efetivo `<think>` `min(configured, max(3*max_tokens/4, 1))` reservando `>= 25%` para saída visível |
| `scar_qw4_visible_stop_scan_floor` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Piso de varredura de `stop_strings` adiando prefixos `[ws]*<think>` e pulando `<think>...</think>` quando `enable_thinking != 0` |
| `scar_qw4_prefix_cache_put` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Inserção LRU RAM+disco `is_root=0` em `ScarQw4PrefixCache` |
| `ScarQw4TokenDrafter` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Índice rolling dual-hash `O(1)` (`896 KiB`, `prev2` + cadeia 4-hop `prev4`) sem modelo draft |
| `ScarQw4SpecStats` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Telemetria especulativa |
| `scar_qw4_token_drafter_create` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Alocador `896 KiB` `ScarQw4TokenDrafter` |
| `scar_qw4_token_drafter_destroy` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Liberador `ScarQw4TokenDrafter` |
| `scar_qw4_token_drafter_reset` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Reset `O(1)` de `ScarQw4TokenDrafter` (preservando `ssd_stream_mode`) |
| `scar_qw4_token_drafter_set_ssd_mode` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Configurador explícito de modo `MoE-LRU` SSD (`ssd_stream_mode`) em `ScarQw4TokenDrafter` |
| `scar_qw4_token_drafter_push` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Inserção `O(1)` 2-gram+4-gram |
| `scar_qw4_token_drafter_push_batch` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Seed em lote de `ScarQw4TokenDrafter` |
| `scar_qw4_token_drafter_propose` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Proposta determinística de continuações |
| `scar_qw4_state_dir_syntax_valid` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Predicado sem estado Law-10 de sintaxe de `--state-dir` (rejeita vazio, `/`, `>= 4000B`, segmentos `> 255B` e segmentos `.`/`..`) |
| `scar_qw4_ensure_secure_state_dir_pinned` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Verificador/criador Law-10 de `--state-dir` com caminhada zero-symlink `O_DIRECTORY\|O_NOFOLLOW` e verificação contínua `(st_dev, st_ino)` contra `pinned_dir_fd_opt` |
| `scar_qw4_ensure_secure_state_dir` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Verificador/criador Law-10 único de `--state-dir` (`lstat` -> `mkdir(0700)` -> `O_DIRECTORY\|O_NOFOLLOW` -> `fstat` dev/ino, rejeita symlinks) |
| `scar_qw4_user_id_to_cartridge_hash` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Hash determinístico com separação de domínio `scar:uscar:user:v1:` para atribuição/GDPR `"user"` (não-zero e fora da faixa `auto_rrr`) |
| `SCAR_QW4_USER_ID_MAX_BYTES` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Teto canônico `256u` bytes para identificadores `"user"` em `/v1/chat/completions`, `/remember` e `/wipe` |
| `SCAR_QW4_STATE_DIR_USCAR_FILENAME` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Nome canônico `"memory.uscar"` do cartucho `.uscar v2` co-localizado em `--state-dir` |
| `ScarQw4UscarWipeRequest` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Struct de requisição `POST /v1/scar/uscar/wipe` (estritamente XOR `cartridge_hash` \| `user` \| `scope:"auto_rrr"`) |
| `scar_qw4_parse_uscar_wipe_request_json_ex` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Parser estrito fail-closed de `/v1/scar/uscar/wipe` com suporte a `cartridge_hash`, `user` e `scope:"auto_rrr"` |
| `scar_qw4_cached_prefill_routed_logits_ex` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Prefill roteado com retorno opcional de logits brutos `[V]` do último token do prompt (Token #0 restrito por PDA) |
| `scar_qw4_live_think_router_step_token_ex` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Passo roteado com saída opcional de logits brutos `[V]` e sinalização `cleared_recent` em `</think>` |
| `scar_qw4_live_think_router_force_close_think_ex` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Injetor determinístico de `</think>\n\n` com captura opcional de logits brutos `[V]` no último token injetado |
| `ScarQw4GrammarSampler` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Handle opaco do PDA restrito (`json_object`/`json_schema`/Qwen4 XML `<tool_call>`) sobre `Tsallis-1.5` + `Noble-8 QMC` + vácuo `0xFFFFFFFFu` |
| `scar_qw4_chat_request_needs_grammar` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Predicado canônico de ativação do PDA (`response_format != TEXT` ou `tool_choice ∈ {REQUIRED, NAMED}`) |
| `scar_qw4_grammar_create_for_request` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Compilador arena estática fail-closed de `ScarQw4GrammarSampler` (zero heap no decode) |
| `scar_qw4_grammar_destroy` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Liberador seguro de `ScarQw4GrammarSampler` |
| `scar_qw4_grammar_clear_recent` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Limpeza do anel espelho `recent_tokens` do sampler restrito (sincronizado com `</think>`) |
| `scar_qw4_grammar_push_recent` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Empilhamento do anel espelho `recent_tokens` do sampler restrito em `scar_qw4_tool_generate_loop` |
| `scar_qw4_grammar_accept_committed_token` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Avanço determinístico do PDA sobre token efetivamente confirmado/emitido |
| `scar_qw4_grammar_select_token_tsallis15` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Seletor soberano exato em subespaço admissível compactado `Tsallis-1.5` + `Noble-8 QMC` + precedência Law-9 de vácuo `0xFFFFFFFFu` |
| `scar_qw4_live_think_router_step_spec` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Passo especulativo router-safe com dry-run de bancos/freio |

### Estado 2 — Uso Único em Header/Shader Compartilhado (`<= 1` consumidor ativo)

| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `SCAR_QW4_DISK_PREFIX_CACHE_MAX_MB` | `native/include/ai/poc/scar_qw4_agent.h` | Teto CLI `16384u` MiB para `--disk-cache-mb` em `scar_qw4_tool_common.h` |
| `SCAR_QW4_PREFIX_CACHE_MAX_MB` | `native/include/ai/poc/scar_qw4_agent.h` | Teto CLI `4096u` MiB para `--cache-mb` em `scar_qw4_serve.c` |
| `ScarQw4WipeTargetKind` | `native/include/ai/poc/scar_qw4_agent.h` | Enum de alvo GDPR (`HASH` / `AUTO_RRR`, 1× tipo de campo em `ScarQw4UscarWipeRequest`) |
| `ScarQw4ResponseFormatMode` | `native/include/ai/poc/scar_qw4_agent.h` | Enum `response_format` OpenAI (`TEXT` / `JSON_OBJECT` / `JSON_SCHEMA`, 1× tipo de campo em `ScarQw4ChatRequest`) |
| `ScarQw4ToolEmitTokFn` | `native/tools/poc/scar_qw4_tool_common.h` | Callback typedef 1× de `ScarQw4ToolGenParams.on_token` em `scar_qw4_tool_common.h` |

### Estado 3 — Dívida DRY Aberta

- **0 itens.**
