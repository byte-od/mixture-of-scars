# Categoria F3a — Motor Qwen4-SCache (`scar_qw4_engine.h`, `scar_qw4_internal.h`) & Helpers Internos

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `F3a`** · **`112` Estado 1 + `7` Estado 2 = `119` símbolos (`0` Estado 3)**

## Categoria F3a — Motor Qwen4-SCache (`scar_qw4_engine.h`, `scar_qw4_internal.h`) & Helpers Internos

### Estado 1 — Canônico Compartilhado (Reuso Obrigatório, Zero Bypass)
| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `SCAR_QW4_MIN_RING_LEN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso canônico `4u` da capacidade do `SlidingRing` SCache Qw4 (`scar_qw4_engine.h` + `scar_qw4_infer.c` + testes) |
| `SCAR_QW4_MAX_RING_LEN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto canônico `2048u` da capacidade do `SlidingRing` SCache Qw4 (`scar_qw4_engine.h` + `C99` + `MSL` + `CUDA` + Gate 31, Wave 2D-0) |
| `SCAR_QW4_MAX_BIORTH_SLOTS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto canônico `256u` da roda dupla biortogonal SCache Qw4 (`scar_qw4_engine.h` + `scar_qw4_engine_cpu.c` + `scar_infer_shaders.metal`) |
| `SCAR_QW4_MAX_HEAD_DIM` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto canônico `1024u` de `head_dim` QSA/SCache GQA (`scar_qw4_engine.h` + `scar_infer_shaders.metal`) |
| `ScarQw4EngineConfig` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Configuração pública unificada dos motores Qwen4-SCache C99, Apple Metal Zero-Copy e CUDA |
| `ScarQw4ModelInfo` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Metadados públicos de topologia (DeltaNet, SCache MH, MoE, HC, PLE, `.uscar v2`) dos motores Qwen4-SCache |
| `ScarQw4StepMetrics` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Telemetria pública por token (`chosen_token`, `is_vacuum`, `uscar_hits`, `delta_bytes == 0`, `uint64_t step_idx`) |
| `scar_qw4_default_engine_config` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Inicializador canônico de `ScarQw4EngineConfig` (`scar_qw4_engine_cpu.c` + `scar_qw4_metal.mm` + `scar_qw4_infer.c` + testes) |
| `scar_qw4_validate_readout_params` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Validador fail-closed único de `(inv_temp > 0, vacuum_kappa, anti_loop_pen)` compartilhado por config & setter dinâmico (C99 + Metal + CUDA) |
| `scar_qw4_validate_engine_config` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Validador fail-closed único de `ScarQw4EngineConfig` (`scar_qw4_engine_cpu.c` + `scar_qw4_metal.mm` + `scar_qw4_cuda.cu`) |
| `scar_qw4_validate_deltanet_geom` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Validador único de geometria GQA DeltaNet (`kd == vd`, `nv % nk == 0`, C99 + Metal + CUDA) |
| `scar_qw4_validate_final_hc` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Validador fail-closed único de `hyper_connection_mixer` raiz (`FINAL_HC`) vs `final_norm` (`scar_qw4_engine_cpu.c` + `scar_qw4_metal.mm` + testes) |
| `scar_qw4_decode_engram_step_f32` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Decodificador O(1) de passo `SCARENG1` (`ple_tok_hist -> e_cat`, `scar_qw4_engine_cpu.c` + `scar_qw4_metal.mm` + `scar_qw4_cuda.cu`) |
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
| `scar_test_qw4_reseal_state_crcs` | `native/tests/scar_qw4_test_fixture.h` | C11 / C++20 | Helper único de resselagem dual CRC32 `SCARQW4S` compartilhado por Gate 30 (C99) e Gate 27l (Metal) |
| `scar_qw4_cpu_state_geom_hash` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Consulta ao vivo do `model_geom_hash` (incl. `.uscar v2`) no motor C99 (`scar_qw4_engine_cpu.c` + `scar_qw4_agent.c` + Gate 30 + Gate 27l) |
| `scar_qw4_cpu_uscar_fingerprint` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Consulta ao vivo do fingerprint 64-bit `.uscar v2` no motor C99 (`scar_qw4_engine_cpu.c` + `scar_qw4_agent.c` + Gate 30 + Gate 27l) |
| `scar_qw4_metal_state_geom_hash` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Consulta ao vivo do `model_geom_hash` (incl. `.uscar v2`) no motor Metal (`scar_qw4_metal.mm` + `scar_qw4_agent.h` + Gate 27l) |
| `scar_qw4_metal_uscar_fingerprint` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Consulta ao vivo do fingerprint 64-bit `.uscar v2` no motor Metal (`scar_qw4_metal.mm` + `scar_qw4_agent.h` + Gate 27l) |
| `SCAR_QW4_STEP_MUTE_USCAR` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Flag `0x0002u` que silencia `.uscar v2` durante captura Online RRR (C99 + Metal + CUDA + testes, Wave D1) |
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
| `scar_qw4_detect_recent_cycle` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Detector determinístico de período de ciclo `1..16` no anel circular `recent_tokens` + `loop_next_tok` (`C99` + `Metal` + `CUDA` + `scar_qw4_agent.h` + Gate 34, Wave 2D-3) |
| `scar_qw4_reactive_pen_f32` | `native/include/scar_qw4_engine.h` | C11 / C++20 / CUDA | Calculadora única de penalidade de repulsão reativa em ciclo (`C99` + `Metal` + `CUDA` + Gate 34, Wave 2D-3) |
| `scar_qw4_init_gpu_sample_params` | `native/include/scar_qw4_internal.h` | C11 / C++20 / CUDA | Construtor único de `ScarGpuQw4SampleParams` (incl. `auto_cap_gain` + detecção reativa de ciclo; `scar_qw4_metal.mm` + `scar_qw4_cuda.cu`, Wave 2D-3) |
| `scar_qw4_hier_invalidate_bank_host` | `native/include/scar_qw4_internal.h` | C11 / C++20 | Invalidador O(1) de bolas `MasterCtrlRing` sobrepostas a um banco em `bank_clear_mask`/`bank_set_tag` (`C99` + `Metal UMA`, Wave 2D-4) |
| `scar_qw4_hier_seal_block_host` | `native/include/scar_qw4_internal.h` | C11 / C++20 | Selador exato FP64 de bloco 32-slots `MasterCtrlRing` com guarda `ring_fp16` (`scar_qw4_internal.h` + `C99`, Wave 2D-4) |
| `scar_qw4_hier_rebuild_all_host` | `native/include/scar_qw4_internal.h` | C11 / C++20 / CUDA | Reconstrutor lazy pós-`load_state` zerando resíduos `EPHEMERAL` e selando blocos cheios (`C99` + `Metal` + `CUDA`, Wave 2D-4) |
| `scar_qw4_calc_drain_ring_sizes` | `native/include/scar_qw4_internal.h` | C11 / C++20 / CUDA | Calculadora overflow-safe única de tamanho do anel drain `Biorth -> .uscar v2` (`C99` + `Metal` + `CUDA` + `scar_qw4_containers.c` + Gate 37, Wave 2E-2) |
| `scar_qw4_calc_work_sc_bytes` | `native/include/scar_qw4_internal.h` | C11 / C++20 / CUDA | Calculadora overflow-safe única de `d_work_sc` (incl. `s_attn_stash` + `surp_stash` + `d_L_h`; `Metal` + `CUDA`, Wave 2E-2) |
| `scar_qw4_populate_gpu_step_metrics` | `native/include/scar_qw4_internal.h` | C11 / C++20 / CUDA | Preenchedor único de `ScarQw4StepMetrics` a partir dos buffers de telemetria GPU (`Metal` + `CUDA`, Wave 2E-2) |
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
| `scar_qw4_raw_f16_matvec` | `native/include/scar_qw4_internal.h` | C11 / C++20 | Matvec FP16 bruto com acumulação FP64 (`engine_cpu.c` + `convert.c`, Wave 2J-4) |
| `scar_qw4_moe_route_topk_tsallis15_f32` | `native/include/scar_qw4_internal.h` | C11 / C++20 | Roteador MoE Top-K + `Tsallis-1.5` (`engine_cpu.c` + sondas QMC `convert.c`, Wave 2J-4) |
| `scar_qw4_validate_collect_calib_args` | `native/include/scar_qw4_internal.h` | C11 / C++20 / CUDA | Validador fail-closed de `collect_calib_stats` (`C99` + `Metal` + `CUDA`, Wave 2J-4) |
| `scar_qw4_calib_sq_to_rms_f32` | `native/include/scar_qw4_internal.h` | C11 / C++20 / CUDA | Conversor fail-closed `sqrt(sq_sum * inv_n)` -> `float >= 0` (`scar_qw4_internal.h` + `scar_qw4_engine_cpu.c`, Wave 2J-4) |
| `scar_qw4_calib_mass_to_f32` | `native/include/scar_qw4_internal.h` | C11 / C++20 / CUDA | Conversor fail-closed `mass_d` -> `float >= 0` (`scar_qw4_internal.h` + `scar_qw4_engine_cpu.c`, Wave 2J-4) |
| `scar_qw4_finalize_calib_2e_host` | `native/include/scar_qw4_internal.h` | C11 / C++20 / CUDA | Finalizador alignment-safe `2^E` `(m, e) -> (gu_col_rms, exp_mass)` compartilhado por `scar_qw4_metal.mm` e `scar_qw4_cuda.cu` (Wave 2J-4) |
| `scar_qw4_cpu_collect_calib_stats` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Coletor empírico `SCARQW4C` C99 (`engine_cpu.c` + `agent.c` + `convert.c` + Gate 39, Wave 2J-4) |
| `scar_qw4_metal_collect_calib_stats` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Coletor empírico `SCARQW4C` Zero-Sync Metal (`metal.mm` + `agent.h` + Gate 27aj, Wave 2J-4) |

### Estado 2 — Uso Único (`<= 1` uso direto ou `1` TU local, Alvo de Promoção Definido)
| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `scar_qw4_cpu_set_readout_params` | `native/include/scar_qw4_engine.h` | Já na C ABI pública (`scar_qw4_engine.h`; ligado via `scar_qw4_agent.c`, promover no 2º chamador direto) |
| `scar_qw4_metal_save_state_file` | `native/include/scar_qw4_engine.h` | Já na C ABI pública (`scar_qw4_engine.h`; ligado via `scar_qw4_agent.h`, promover no 2º chamador direto) |
| `scar_qw4_metal_load_state_file` | `native/include/scar_qw4_engine.h` | Já na C ABI pública (`scar_qw4_engine.h`; ligado via `scar_qw4_agent.h`, promover no 2º chamador direto) |
| `scar_qw4_validate_step_flags` | `native/include/scar_qw4_engine.h` | Já em `scar_qw4_engine.h` (wrapper `K=1` sobre `scar_qw4_validate_step_flags_ex`, Wave 2D-0) |
| `scar_qw4_validate_prefill_args` | `native/include/scar_qw4_engine.h` | Já em `scar_qw4_engine.h` (wrapper `K=1` sobre `scar_qw4_validate_prefill_args_ex`, Wave 2D-0) |
| `scar_qw4_scache_swap_slot_host` | `native/include/scar_qw4_internal.h` | Já em `scar_qw4_internal.h` (swap in-place FP32/FP16 + aux de dois slots `ScarRingBank`, `1×` em `scar_qw4_scache_reverse_range_host`, Wave 2D-2) |
| `scar_qw4_state_v2_flags_from_cfg` | `native/include/scar_qw4_internal.h` | Já em `scar_qw4_internal.h` (derivador `1×` em `scar_qw4_state_bind_init_common`, Wave 2D-2) |

### Estado 3 — Dívida DRY Aberta
- **0 itens.**
