# Categoria F3 — `scar_qw4_engine.h`, `scar_qw4_internal.h`, `scar_qw4_agent.h` & `PrefixCache`/ChatML

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `F3`** · **`235` Estado 1 + `6` Estado 2 = `241` símbolos (`0` Estado 3)**

## Categoria F3 — `scar_qw4_engine.h`, `scar_qw4_internal.h`, `scar_qw4_agent.h` & `PrefixCache`/ChatML

### Estado 1 — Canônico Compartilhado (Reuso Obrigatório, Zero Bypass)
| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `SCAR_QW4_MIN_RING_LEN` | `native/include/scar_math_2e_core.inc` | All | Piso canônico `4u` da capacidade do `SlidingRing` SCache Qw4 |
| `SCAR_QW4_MAX_RING_LEN` | `native/include/scar_math_2e_core.inc` | All | Teto canônico `2048u` da capacidade do `SlidingRing` SCache Qw4 |
| `SCAR_QW4_MAX_BIORTH_SLOTS` | `native/include/scar_math_2e_core.inc` | All | Teto canônico `256u` da roda dupla biortogonal SCache Qw4 |
| `SCAR_QW4_MAX_HEAD_DIM` | `native/include/scar_math_2e_core.inc` | All | Teto canônico `1024u` de `head_dim` QSA/SCache GQA |
| `ScarQw4EngineConfig` | `native/include/scar_qw4_engine.h` | C/C++ | Configuração pública unificada dos motores Qwen4-SCache C99, Apple Metal Zero-Copy e CUDA |
| `ScarQw4ModelInfo` | `native/include/scar_qw4_engine.h` | C/C++ | Metadados públicos de topologia (DeltaNet, SCache MH, MoE, HC, PLE, `.uscar v2`) dos motores Qwen4-SCache |
| `ScarQw4StepMetrics` | `native/include/scar_qw4_engine.h` | C/C++ | Telemetria pública por token (`chosen_token`, `is_vacuum`, `uscar_hits`, `delta_bytes == 0`, `uint64_t step_idx`) |
| `scar_qw4_default_engine_config` | `native/include/scar_qw4_engine.h` | C/C++ | Inicializador canônico de `ScarQw4EngineConfig` |
| `scar_qw4_validate_readout_params` | `native/include/scar_qw4_engine.h` | C/C++ | Validador fail-closed único de `(inv_temp > 0, vacuum_kappa, anti_loop_pen)` |
| `scar_qw4_validate_engine_config` | `native/include/scar_qw4_engine.h` | C/C++ | Validador fail-closed único de `ScarQw4EngineConfig` |
| `scar_qw4_validate_final_hc` | `native/include/scar_qw4_engine.h` | C/C++ | Validador fail-closed único de `hyper_connection_mixer` raiz (`FINAL_HC`) vs `final_norm` |
| `scar_qw4_decode_engram_reader_step_f32` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Decodificador O(1) único de passo `SCARENG1` (1 checagem `use_cache`/token) |
| `scar_qw4_validate_routed_expert_proj_dims` | `native/include/scar_qw4_internal.h` | C/C++/CUDA | Validador único independente de ordem `[2*moe_inter, D]` / `[D, moe_inter]` de especialistas roteados |
| `scar_qw4_validate_shared_expert_proj_dims` | `native/include/scar_qw4_internal.h` | C/C++/CUDA | Validador único independente de ordem `[sh_inter, D]` / `[D, sh_inter]` |
| `scar_qw4_validate_shared_expert_blob` | `native/include/scar_qw4_internal.h` | C/C++/CUDA | Validador Law-1 independente de ordem dos 3 blobs `shared_expert` (`scar_rank <= 64`, `nt > 0`, `*io_sh_inter`) |
| `scar_qw4_validate_ple_layer_geom` | `native/include/scar_qw4_internal.h` | C/C++/CUDA | Validador Law-1 único da subcamada PLE/Engram (`key/val/conv1d/norms` vs `ScarEngramHeaderV1`) |
| `scar_qw4_cpu_block_gemv_f32` | `native/include/scar_qw4_engine.h` | C/C++ | Block-GEMV ortogonal-adjunto de referência C99 sobre `SC2DSCAR v2` estendido |
| `scar_qw4_cpu_open` | `native/include/scar_qw4_engine.h` | C/C++ | Abertura fail-closed do motor C99 Qwen4-SCache |
| `SCAR_QW4_STEP_SKIP_READOUT` | `native/include/scar_qw4_engine.h` | C/C++ | Flag `0x0001u` para pular `lm_head` + sampler em tokens intermediários de prefill preservando estado $\mathcal{O}(1)$ idêntico |
| `scar_qw4_cpu_step_token_ex` | `native/include/scar_qw4_engine.h` | C/C++ | Passo $\mathcal{O}(1)$ C99 com flags (`SCAR_QW4_STEP_SKIP_READOUT`) |
| `scar_qw4_cpu_prefill_tokens` | `native/include/scar_qw4_engine.h` | C/C++ | Prefill em lote C99 atômico |
| `scar_qw4_cpu_step_token` | `native/include/scar_qw4_engine.h` | C/C++ | Passo $\mathcal{O}(1)$ por token do motor C99 Qwen4-SCache |
| `scar_qw4_cpu_close` | `native/include/scar_qw4_engine.h` | C/C++ | Encerramento seguro do motor C99 Qwen4-SCache |
| `scar_qw4_cpu_clear_recent_tokens` | `native/include/scar_qw4_engine.h` | C/C++ | Limpeza O(1) exclusiva do anel anti-loop recente C99 (preserva SCache/DeltaNet/PLE/step_idx) |
| `scar_qw4_cpu_state_snapshot_bytes` | `native/include/scar_qw4_engine.h` | C/C++ | Consulta de tamanho exato 64B-alinhado de snapshot `SCARQW4S` C99 |
| `scar_qw4_cpu_save_state_mem` | `native/include/scar_qw4_engine.h` | C/C++ | Serialização $\mathcal{O}(1)$ em RAM de estado C99 |
| `scar_qw4_cpu_load_state_mem` | `native/include/scar_qw4_engine.h` | C/C++ | Restauração transacional $\mathcal{O}(1)$ de snapshot `SCARQW4S` em C99 |
| `scar_qw4_cpu_save_state_file` | `native/include/scar_qw4_engine.h` | C/C++ | Exportação atômica em disco `.qw4state` C99 |
| `scar_qw4_cpu_load_state_file` | `native/include/scar_qw4_engine.h` | C/C++ | Carga segura (`O_NOFOLLOW`) de arquivo `.qw4state` C99 |
| `scar_qw4_metal_open` | `native/include/scar_qw4_engine.h` | C/C++ | Abertura multi-window Zero-Copy do motor Apple Metal Qwen4-SCache |
| `scar_qw4_metal_step_token_ex` | `native/include/scar_qw4_engine.h` | C/C++ | Passo $\mathcal{O}(1)$ Metal com flags (`SCAR_QW4_STEP_SKIP_READOUT`) |
| `scar_qw4_metal_prefill_tokens` | `native/include/scar_qw4_engine.h` | C/C++ | Prefill em lote Metal (`B <= 128`, weight-reuse GEMM + Zero-Sync indirect MoE + overlap Hit/Miss LRU) |
| `scar_qw4_metal_step_token` | `native/include/scar_qw4_engine.h` | C/C++ | Passo Zero-Sync (1 `MTLCommandBuffer`/token) do motor Metal Qwen4-SCache |
| `scar_qw4_metal_close` | `native/include/scar_qw4_engine.h` | C/C++ | Encerramento Law-10 ARC do motor Metal Qwen4-SCache |
| `scar_qw4_metal_clear_recent_tokens` | `native/include/scar_qw4_engine.h` | C/C++ | Limpeza O(1) exclusiva do anel anti-loop recente Metal (preserva SCache/DeltaNet/PLE/step_idx) |
| `scar_qw4_metal_state_snapshot_bytes` | `native/include/scar_qw4_engine.h` | C/C++ | Consulta de tamanho exato 64B-alinhado de snapshot `SCARQW4S` Metal |
| `scar_qw4_metal_save_state_mem` | `native/include/scar_qw4_engine.h` | C/C++ | Serialização $\mathcal{O}(1)$ em RAM de estado Metal (`@autoreleasepool` + guarda `state_poisoned`) |
| `scar_qw4_metal_load_state_mem` | `native/include/scar_qw4_engine.h` | C/C++ | Restauração transacional $\mathcal{O}(1)$ em Metal (cross-backend C99 $\leftrightarrow$ Metal) |
| `ScarQw4MetalLruStats` | `native/include/scar_qw4_engine.h` | C/C++ | Telemetria transparente de Modo Budgeted MoE Expert LRU (`enabled`, `wired_zc_bytes`, `pool_bytes`, `pool_slots`, `hits/misses/evictions`) |
| `scar_qw4_metal_get_lru_stats` | `native/include/scar_qw4_engine.h` | C/C++ | Consulta de estatísticas do Budgeted MoE Expert LRU Metal |
| `scar_qw4_metal_block_gemv_f32` | `native/include/scar_qw4_engine.h` | C/C++ | Block-GEMV Metal standalone sobre `SC2DSCAR v2` estendido |
| `scar_test_qw4_reseal_state_crcs` | `native/tests/scar_qw4_test_fixture.h` | C/C++ | Helper único de resselagem dual CRC32 `SCARQW4S` para suítes adversariais C99/Metal |
| `scar_qw4_cpu_state_geom_hash` | `native/include/scar_qw4_engine.h` | C/C++ | Consulta ao vivo do `model_geom_hash` (incl. `.uscar v2`) no motor C99 |
| `scar_qw4_cpu_uscar_fingerprint` | `native/include/scar_qw4_engine.h` | C/C++ | Consulta ao vivo do fingerprint 64-bit `.uscar v2` no motor C99 |
| `scar_qw4_metal_state_geom_hash` | `native/include/scar_qw4_engine.h` | C/C++ | Consulta ao vivo do `model_geom_hash` (incl. `.uscar v2`) no motor Metal |
| `scar_qw4_metal_uscar_fingerprint` | `native/include/scar_qw4_engine.h` | C/C++ | Consulta ao vivo do fingerprint 64-bit `.uscar v2` no motor Metal |
| `SCAR_QW4_STEP_MUTE_USCAR` | `native/include/scar_qw4_engine.h` | C/C++ | Flag `0x0002u` que silencia `.uscar v2` durante captura Online RRR |
| `scar_qw4_validate_uscar_remember_args` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Validador fail-closed de `uscar_remember_tokens` |
| `ScarQw4ScacheLayerSizes` | `native/include/scar_qw4_internal.h` | C/C++/CUDA | Tamanhos overflow-safe de buffers O(1) `SCache MH` |
| `scar_qw4_calc_scache_layer_sizes` | `native/include/scar_qw4_internal.h` | C/C++/CUDA | Calculador único de buffers O(1) `SCache MH` |
| `scar_qw4_state_bind_init_common` | `native/include/scar_qw4_internal.h` | C/C++/CUDA | Inicializador único de `ScarQw4StateEngineBind` |
| `SCAR_QW4_STEP_ROUTE_SHIFT` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Shift `8u` do campo `write_bank` em `step_flags` |
| `SCAR_QW4_STEP_ROUTE_MASK` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Máscara `0x0F00u` do campo `write_bank` em `step_flags` |
| `SCAR_QW4_STEP_KNOWN_MASK` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Máscara `0x0F03u` de bits conhecidos em `step_flags` |
| `scar_qw4_step_flags_route_bank` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Extrator canônico de `write_bank` em `step_flags` |
| `scar_qw4_step_flags_pack_route_bank` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Empacotador simétrico `(bank << SCAR_QW4_STEP_ROUTE_SHIFT) & SCAR_QW4_STEP_ROUTE_MASK` |
| `scar_qw4_validate_ring_banks` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Validador único fail-closed de partição `ScarRingBank` (`K=1 => PROMOTE`, ordem canônica, `persisted`, `min_prom_cap`, `min_prom_evict_step`) |
| `scar_qw4_validate_bank_clear_mask` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Validador único fail-closed de `bank_clear_mask` preservando invariantes `SCARQW4S v1` em `K=1` |
| `scar_qw4_write_bank_specs_to_meta` | `native/include/scar_codec_internal.h` | C/C++/CUDA | Escritor único do espelho `bank_spec[0..nb-1]` em `d_sc_meta` |
| `scar_qw4_scache_clear_banks_host` | `native/include/scar_qw4_internal.h` | C/C++ | Limpeza seletiva O(1) host/UMA de `ScarRingBank` |
| `scar_qw4_validate_step_flags_ex` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Validador fail-closed de `step_flags` + `route_bank < num_banks` |
| `scar_qw4_validate_prefill_args_ex` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Pré-validador atômico de prefill com `num_banks` |
| `scar_qw4_cpu_bank_clear_mask` | `native/include/scar_qw4_engine.h` | C/C++ | Limpeza seletiva O(1) de bancos `ScarRingBank` C99 |
| `scar_qw4_metal_bank_clear_mask` | `native/include/scar_qw4_engine.h` | C/C++ | Limpeza seletiva O(1) de bancos `ScarRingBank` Metal |
| `scar_qw4_cuda_bank_clear_mask` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Limpeza seletiva O(1) de bancos `ScarRingBank` CUDA |
| `SCAR_QW4_BANK_NONE` | `native/include/scar_qw4_engine.h` | C/C++ | Sentinela `0xFFu` de papel de banco ausente em `ScarQw4RingBankRoles` |
| `ScarQw4RingProfile` | `native/include/scar_qw4_engine.h` | C/C++ | Enum canônico de perfis `ScarRingBank` (`SINGLE`/`THINK`/`AGENT`/`AGENT_PRO`) |
| `ScarQw4RingBankRoles` | `native/include/scar_qw4_engine.h` | C/C++ | Papéis estruturais `{ctx_bank, tool_bank, diag_bank, goal_bank, think_bank, has_supersede, goal_cap}` derivados de `ScarQw4RingBankSpec[]` |
| `scar_qw4_parse_ring_profile_str` | `native/include/scar_qw4_engine.h` | C/C++ | Parser fail-closed de `--ring-profile single\|think\|agent\|agent-pro` |
| `scar_qw4_apply_ring_profile` | `native/include/scar_qw4_engine.h` | C/C++ | Aplicador transacional floor+slack-shave de partição `ScarRingBank` |
| `scar_qw4_ring_bank_roles` | `native/include/scar_qw4_engine.h` | C/C++ | Resolvedor único de `ScarQw4RingBankRoles` |
| `scar_qw4_ring_profile_name_from_banks` | `native/include/scar_qw4_engine.h` | C/C++ | Rotulador canônico `single\|think\|agent\|agent-pro\|custom` para `/health` e banner |
| `scar_qw4_banks_have_flag` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Predicado único de presença de flag de política em `ScarQw4RingBankSpec[]` |
| `scar_qw4_banks_have_supersede` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Predicado único multi-banco (`num_banks >= 2u`) de plano `ring_tag` `SUPERSEDE` (evita deriva single-bank em C99/Metal/CUDA) |
| `scar_qw4_validate_bank_set_tag` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Validador único fail-closed de `bank_set_tag` |
| `scar_qw4_validate_route_step` | `native/include/scar_qw4_engine.h` | C/C++ | Validador per-token fail-closed de `(raw_route, tag)` sem alocação |
| `scar_qw4_validate_route_ids_ex` | `native/include/scar_qw4_engine.h` | C/C++ | Validador único fail-closed de `(route_ids, route_tags)` com fronteiras `CLEAR_BEFORE`/`SUPERSEDE_BEFORE` |
| `scar_qw4_should_dispatch_biorth` | `native/include/scar_qw4_internal.h` | C/C++/CUDA | Guarda única de despacho `6b` cobrindo `PROMOTE` e transbordo `FREEZE_ONCE -> Bank 0` |
| `scar_qw4_scache_reverse_range_host` | `native/include/scar_qw4_internal.h` | C/C++ | Reversor in-place zero-scratch de faixa de slots `ScarRingBank` |
| `scar_qw4_scache_compact_remove_tag_host` | `native/include/scar_qw4_internal.h` | C/C++ | Compactação cronológica zero-scratch 3-reversões por `ring_tag` |
| `scar_qw4_cpu_bank_set_tag` | `native/include/scar_qw4_engine.h` | C/C++ | Setter/supersede O(1) de tag `ArtifactRing` C99 |
| `scar_qw4_metal_bank_set_tag` | `native/include/scar_qw4_engine.h` | C/C++ | Setter/supersede O(1) de tag `ArtifactRing` Metal |
| `scar_qw4_cuda_bank_set_tag` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Setter/supersede O(1) Zero-Sync de tag `ArtifactRing` CUDA |
| `scar_qw4_detect_recent_cycle` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Detector determinístico de período de ciclo `1..16` no anel circular `recent_tokens` + `loop_next_tok` |
| `SCAR_QW4_THINK_MDL_P1_MIN_REPS` | `native/include/scar_qw4_engine.h` | C/C++ | Piso canônico `8u` de repetições consecutivas `p=1` para disparo do freio MDL `<think>` |
| `SCAR_QW4_THINK_MDL_MIN_SPAN` | `native/include/scar_qw4_engine.h` | C/C++ | Span mínimo canônico `24u` tokens (`r*p >= 24`) para disparo do freio MDL `<think>` |
| `SCAR_QW4_THINK_MDL_MIN_REPS` | `native/include/scar_qw4_engine.h` | C/C++ | Repetições mínimas canônicas `3u` (`r >= 3`) para disparo do freio MDL `<think>` |
| `scar_qw4_detect_think_loop_mdl` | `native/include/scar_qw4_engine.h` | C/C++ | Detector determinístico MDL anti-falso-positivo de loop `<think>` (`p=1 r>=8`; `p∈[2..16] r>=3 && r*p>=24`, `r_need*p <= rlen`) |
| `scar_qw4_reactive_pen_f32` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Calculadora única de penalidade de repulsão reativa em ciclo |
| `scar_qw4_init_gpu_sample_params` | `native/include/scar_qw4_internal.h` | C/C++/CUDA | Construtor único de `ScarGpuQw4SampleParams` (incl. `auto_cap_gain` + detecção reativa de ciclo) |
| `scar_qw4_hier_invalidate_bank_host` | `native/include/scar_qw4_internal.h` | C/C++ | Invalidador O(1) de bolas `MasterCtrlRing` sobrepostas a um banco em `bank_clear_mask`/`bank_set_tag` |
| `scar_qw4_hier_seal_block_host` | `native/include/scar_qw4_internal.h` | C/C++ | Selador exato FP64 de bloco 32-slots `MasterCtrlRing` com guarda `ring_fp16` |
| `scar_qw4_hier_rebuild_all_host` | `native/include/scar_qw4_internal.h` | C/C++/CUDA | Reconstrutor lazy pós-`load_state` zerando resíduos `EPHEMERAL` e selando blocos cheios |
| `scar_qw4_calc_drain_ring_sizes` | `native/include/scar_qw4_internal.h` | C/C++/CUDA | Calculadora overflow-safe única de tamanho do anel drain `Biorth -> .uscar v2` |
| `scar_qw4_calc_work_sc_bytes` | `native/include/scar_qw4_internal.h` | C/C++/CUDA | Calculadora overflow-safe única de `d_work_sc` (incl. `s_attn_stash` + `surp_stash` + `d_L_h` + `chunk_stash`) |
| `scar_qw4_populate_gpu_step_metrics` | `native/include/scar_qw4_internal.h` | C/C++/CUDA | Preenchedor único de `ScarQw4StepMetrics` a partir dos buffers de telemetria GPU |
| `scar_qw4_cpu_uscar_remember_tokens` | `native/include/scar_qw4_engine.h` | C/C++ | Captura e gravação de cartucho `.uscar v2` C99 com zeroização `scar_secure_zero_mem` |
| `scar_qw4_cpu_uscar_drain_biorth` | `native/include/scar_qw4_engine.h` | C/C++ | Drenagem Online RRR `Biorth -> .uscar v2` C99 |
| `scar_qw4_cpu_uscar_get_stats` | `native/include/scar_qw4_engine.h` | C/C++ | Consulta de estatísticas `.uscar v2` C99 |
| `scar_qw4_metal_uscar_remember_tokens` | `native/include/scar_qw4_engine.h` | C/C++ | Captura e gravação de cartucho `.uscar v2` Metal com zeroização `scar_secure_zero_mem` |
| `scar_qw4_metal_uscar_drain_biorth` | `native/include/scar_qw4_engine.h` | C/C++ | Drenagem Online RRR `Biorth -> .uscar v2` Metal |
| `scar_qw4_metal_uscar_get_stats` | `native/include/scar_qw4_engine.h` | C/C++ | Consulta de estatísticas `.uscar v2` Metal |
| `scar_qw4_extract_bank_rvals` | `native/include/scar_qw4_internal.h` | C/C++/CUDA | Extração canônica de `brvals[SCAR_QW4_MAX_RING_BANKS]` para `scar_qw4_hier_rebuild_all_host` |
| `scar_qw4_uscar_refresh_hdr` | `native/include/scar_qw4_internal.h` | C/C++/CUDA | Atualização CRC32-verificada de `UScarHeaderV2` em `MAP_SHARED` |
| `scar_qw4_uscar_plan_capture` | `native/include/scar_qw4_internal.h` | C/C++/CUDA | Planejador único de captura Online RRR `(r_use, max_obs, stride)` |
| `scar_qw4_uscar_mint_from_cap_rows` | `native/include/scar_qw4_internal.h` | C/C++/CUDA | Unpack + causal targets + `uscar_v2_mint_rrr_cartridge` + refresh + `scar_secure_zero_mem` |
| `scar_qw4_unit_row_2e_knorm_f32` | `native/include/scar_qw4_internal.h` | C/C++ | Normalização unitária `2^E` host retornando `knorm_u32` empacotado 32-bit sem clamp `FLT_MAX` |
| `scar_qw4_biorth_rebuild_ginv_all_host` | `native/include/scar_qw4_internal.h` | C/C++/CUDA | Reconstrutor único FP64 Cholesky de `sc_biorth_ginv` + `u_loo` pós-`load_state` |
| `scar_qw4_validate_spec_verify_args` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Validador fail-closed de `spec_verify_tokens` rejeitando `SKIP_READOUT` |
| `scar_qw4_spec_verify_seq_cb` | `native/include/scar_qw4_engine.h` | C/C++/CUDA | Verificador sequencial early-exit único (`C99` + `CUDA` + fallback `Metal`) |
| `scar_qw4_cpu_spec_verify_tokens` | `native/include/scar_qw4_engine.h` | C/C++ | Verificação especulativa C99 |
| `scar_qw4_metal_spec_verify_tokens` | `native/include/scar_qw4_engine.h` | C/C++ | Verificação especulativa Zero-SCache-Clone Metal (`scar_qw4_metal.mm` + `scar_qw4_agent.h`) |
| `scar_qw4_metal_set_readout_params` | `native/include/scar_qw4_engine.h` | C/C++ | Atualização readout-only `Tsallis-1.5`/vácuo/anti-loop em Metal (`scar_qw4_metal.mm` + `scar_qw4_agent.h`) |
| `scar_qw4_raw_f16_matvec` | `native/include/scar_qw4_internal.h` | C/C++ | Matvec FP16 bruto com acumulação FP64 |
| `scar_qw4_moe_route_topk_tsallis15_f32` | `native/include/scar_qw4_internal.h` | C/C++ | Roteador MoE Top-K + `Tsallis-1.5` (`scar_qw4_engine_cpu.c` + sondas QMC `scar_qw4_convert.c`) |
| `scar_qw4_init_model_info_base` | `native/include/scar_qw4_internal.h` | C/C++/CUDA | Inicializador base único de `ScarQw4ModelInfo` em `scar_qw4_{cpu,metal,cuda}_open` |
| `scar_qw4_validate_collect_calib_args` | `native/include/scar_qw4_internal.h` | C/C++/CUDA | Validador fail-closed de `collect_calib_stats` |
| `scar_qw4_calib_sq_to_rms_f32` | `native/include/scar_qw4_internal.h` | C/C++/CUDA | Conversor fail-closed `sqrt(sq_sum * inv_n)` -> `float >= 0` |
| `scar_qw4_calib_mass_to_f32` | `native/include/scar_qw4_internal.h` | C/C++/CUDA | Conversor fail-closed `mass_d` -> `float >= 0` |
| `scar_qw4_finalize_calib_2e_host` | `native/include/scar_qw4_internal.h` | C/C++/CUDA | Finalizador alignment-safe `2^E` `(m, e) -> (gu_col_rms, exp_mass)` |
| `SCAR_QW4_MOE_LRU_FORCE_OFF` | `native/include/scar_qw4_engine.h` | C/C++ | Sentinela `-1` de `ScarQw4EngineConfig.moe_lru_budget_mb` forçando Full-ZC (sobrescreve `SCAR_METAL_MOE_LRU_BUDGET_MB`) |
| `SCAR_QW4_MOE_LRU_MAX_BUDGET_MB` | `native/include/scar_qw4_engine.h` | C/C++ | Teto canônico `1048576` MiB (`1 TiB`) de `ScarQw4EngineConfig.moe_lru_budget_mb` e `--moe-lru-mb` |
| `scar_qw4_calc_full_zc_rwss_thresh_bytes` | `native/include/scar_qw4_internal.h` | C/C++ | Limiar overflow-safe `87.5%` RWSS (`(rwss/8)*7`) compartilhado por auto Full-ZC e `scar_qw4_calc_moe_lru_auto_cap_bytes` |
| `scar_qw4_calc_os_headroom_bytes` | `native/include/scar_qw4_internal.h` | C/C++ | Reserva conservadora de OS/scratch `min(512 MiB, rwss/16)` compartilhada por `scar_qw4_calc_moe_lru_auto_cap_bytes` e `scar_qw4_metal.mm` |
| `scar_qw4_calc_moe_lru_auto_cap_bytes` | `native/include/scar_qw4_internal.h` | C/C++ | Calculadora única de folga GPU (`70%` RWSS sob `F_NOCACHE`, `55%` fallback, `87.5%` Full-ZC) |
| `scar_qw4_calc_s3fifo_caps` | `native/include/scar_qw4_internal.h` | C/C++ | Dimensionador único de filas `S3-FIFO-MoE` (`10%` `< 256` slots, `20%` `>= 256` slots, `2x` Ghost) |
| `scar_qw4_align_4k_dma_slot_stride` | `native/include/scar_qw4_internal.h` | C/C++ | Alinhador overflow-safe a `4 KiB` + folga de `4 KiB` para DMA direto `F_NOCACHE` (`>= 64 KiB`) |
| `scar_qw4_init_gpu_scache_params` | `native/include/scar_qw4_internal.h` | C/C++/CUDA | Inicializador único de `ScarGpuQw4ScacheParams` compartilhado por Metal (`chunk` + `step`) e CUDA (`has_tag`, `write_tag` mascarado por `SUPERSEDE`, `hier_block_sz`) |
| `ScarQw4SlabAliasPlan` | `native/include/scar_qw4_internal.h` | C/C++ | Plano determinístico de aliasing temporal dos 2 slabs ping-pong de prefill na cauda dos pools `S3-FIFO` |
| `scar_qw4_plan_slab_alias` | `native/include/scar_qw4_internal.h` | C/C++ | Planejador C99 puro (overflow-safe, sem cruzamento de `MTLBuffer`, pulando caudas parciais) de aliasing `LayerMoESlab <-> S3-FIFO` |
| `scar_qw4_cpu_collect_calib_stats` | `native/include/scar_qw4_engine.h` | C/C++ | Coletor empírico `SCARQW4C` C99 |
| `scar_qw4_metal_collect_calib_stats` | `native/include/scar_qw4_engine.h` | C/C++ | Coletor empírico `SCARQW4C` Zero-Sync Metal (`scar_qw4_metal.mm` + `scar_qw4_agent.h`) |
| `ScarQw4BackendOps` | `native/include/scar_qw4_agent.h` | C/C++ | Vtable backend-agnóstica C99/Metal/CUDA (incl. `collect_calib_stats`) para ferramentas, servidor HTTP e benchmarks agênticos |
| `scar_qw4_backend_init_cpu` | `native/include/scar_qw4_agent.h` | C/C++ | Inicializador de `ScarQw4BackendOps` sobre `ScarQw4CpuEngine` |
| `scar_qw4_backend_init_metal` | `native/include/scar_qw4_agent.h` | C/C++ | Inicializador inline de `ScarQw4BackendOps` sobre `ScarQw4MetalEngine` |
| `ScarQw4PrefixCache` | `native/include/scar_qw4_agent.h` | C/C++ | Cache LRU em RAM de snapshots `SCARQW4S` com teto duplo (`max_entries` + `max_total_bytes`) e epoch GDPR |
| `scar_qw4_prefix_cache_create` | `native/include/scar_qw4_agent.h` | C/C++ | Criador fail-closed de `ScarQw4PrefixCache` |
| `scar_qw4_prefix_cache_destroy` | `native/include/scar_qw4_agent.h` | C/C++ | Destruidor sem vazamentos de `ScarQw4PrefixCache` |
| `scar_qw4_prefix_cache_find_longest` | `native/include/scar_qw4_agent.h` | C/C++ | Busca de maior prefixo estrito `m < n` com `memcmp` exato |
| `scar_qw4_cached_prefill` | `native/include/scar_qw4_agent.h` | C/C++ | Pipeline único de prefill com restauração de prefixo `SCARQW4S` + anti-loop só-geração |
| `scar_qw4_is_stop_token` | `native/include/scar_qw4_agent.h` | C/C++ | Predicado único de token de parada (`eos_id`, `<\|im_end\|>`, `<\|endoftext\|>`, sempre após `is_vacuum`) |
| `scar_qw4_chat_request_free` | `native/include/scar_qw4_agent.h` | C/C++ | Liberação segura de `ScarQw4ChatRequest` |
| `scar_qw4_parsed_output_free` | `native/include/scar_qw4_agent.h` | C/C++ | Liberação segura de `ScarQw4ParsedOutput` |
| `scar_qw4_parse_chat_request_json` | `native/include/scar_qw4_agent.h` | C/C++ | Parser OpenAI `/v1/chat/completions` sobre `ScarJsonCursor` rejeitando `n != 1` e `logprobs: true` |
| `scar_qw4_format_chat_prompt` | `native/include/scar_qw4_agent.h` | C/C++ | Formatador Qwen4 ChatML + `<tools>` + `<tool_response>` com fronteira `sys_prefix_bytes` |
| `scar_qw4_parse_assistant_output` | `native/include/scar_qw4_agent.h` | C/C++ | Wrapper de conveniência (`tools_raw_json_opt = NULL, allow_tool_calls = 1`) sobre `scar_qw4_parse_assistant_output_opts` |
| `scar_qw4_stream_decoder_init` | `native/include/scar_qw4_agent.h` | C/C++ | Inicializador do decodificador incremental UTF-8 4-bytes + holdback de tags SSE |
| `scar_qw4_stream_decoder_feed` | `native/include/scar_qw4_agent.h` | C/C++ | Alimentador incremental UTF-8/tags SSE |
| `scar_qw4_stream_decoder_finish` | `native/include/scar_qw4_agent.h` | C/C++ | Flush final com `U+FFFD` para UTF-8 truncado em EOS |
| `scar_qw4_map_temp_to_tsallis_inv_temp` | `native/include/scar_qw4_agent.h` | C/C++ | Mapeamento soberano `temperature >= 0 -> inv_temp > 0` finito `Tsallis-1.5` (zero `argmax`) |
| `scar_qw4_tool_opts_init` | `native/tools/scar_qw4_tool_common.h` | C/C++ | Inicializador comum de `ScarQw4ToolOpts` |
| `scar_qw4_tool_parse_common_opt` | `native/tools/scar_qw4_tool_common.h` | C/C++ | Parser CLI comum Law-10 (`--model/--engram/--bpe/--uscar/--load-state/--save-state/--ring-len/--temp/...`) |
| `scar_qw4_tool_print_common_opts` | `native/tools/scar_qw4_tool_common.h` | C/C++ | Impressor único de `--help` para as 26 flags comuns |
| `scar_qw4_tool_open_engine` | `native/tools/scar_qw4_tool_common.h` | C/C++ | Abertura backend-agnóstica |
| `scar_qw4_tool_close_engine` | `native/tools/scar_qw4_tool_common.h` | C/C++ | Fechamento seguro de `ScarQw4ToolEngine` |
| `scar_qw4_tool_build_mini_fixture` | `native/tools/scar_qw4_tool_common.h` | C/C++ | Construtor único de fixture sintético `SCARQW41` + `SCARBPE1` + `.uscar v2` |
| `SCAR_QW4_DISK_PREFIX_CACHE_MAX_ENTRIES` | `native/include/scar_qw4_agent.h` | C/C++ | Teto canônico `64u` de entradas persistentes `SCARQW4P v1` em `--state-dir` |
| `scar_qw4_prefix_cache_attach_disk_dir` | `native/include/scar_qw4_agent.h` | C/C++ | Anexação `dir_fd` `O_DIRECTORY\|O_NOFOLLOW` + scan leve + auto-unlink GDPR de `--state-dir` |
| `scar_qw4_prefix_cache_purge` | `native/include/scar_qw4_agent.h` | C/C++ | Purga completa com zeroização RAM + `unlinkat()` de `.qw4pfx` em disco + atualização de `uscar_fingerprint` |
| `scar_qw4_prefix_cache_get_stats` | `native/include/scar_qw4_agent.h` | C/C++ | Consulta de estatísticas híbridas RAM + disco de `ScarQw4PrefixCache` |
| `ScarQw4ToolChoiceMode` | `native/include/scar_qw4_agent.h` | C/C++ | Enum canônico de modo `tool_choice` (`AUTO`/`NONE`/`REQUIRED`/`NAMED`, zero logit masking) |
| `scar_qw4_parse_uscar_wipe_request_json` | `native/include/scar_qw4_agent.h` | C/C++ | Parser estrito allowlist de `POST /v1/scar/uscar/wipe` (`0xHEX` ou `u64 > 0`) |
| `scar_qw4_parse_assistant_output_opts` | `native/include/scar_qw4_agent.h` | C/C++ | Parser de saída assistente com controle `allow_tool_calls` para `tool_choice: "none"` |
| `scar_qw4_stream_decoder_init_ex` | `native/include/scar_qw4_agent.h` | C/C++ | Inicializador SSE com `ignore_tool_calls` para paridade com `tool_choice: "none"` |
| `ScarQw4UsageMetrics` | `native/include/scar_qw4_agent.h` | C/C++ | Struct de telemetria unificada `/v1/chat/completions` incl. `uscar_hits` |
| `scar_qw4_build_chat_response_json_ex` | `native/include/scar_qw4_agent.h` | C/C++ | Serializador JSON OpenAI com `ScarQw4UsageMetrics` + `uscar_hits` |
| `scar_qw4_format_chat_prompt_ex` | `native/include/scar_qw4_agent.h` | C/C++ | Formatador ChatML Qwen4 estendido expondo `out_sys_prefix_bytes_opt` + `out_turn_prefix_bytes_opt` e alinhamento `<think>\n\n</think>\n\n` |
| `scar_qw4_resolve_prefix_token_len` | `native/include/scar_qw4_agent.h` | C/C++ | Resolvedor $\mathcal{O}(n)$ sem reconstrução de HT BPE com verificação de barreira especial + fallback exato `memcmp` |
| `scar_qw4_cached_prefill_ex` | `native/include/scar_qw4_agent.h` | C/C++ | Prefill cacheado com checkpoint BPE-invariante `save_prefix_len_opt` e tag `is_root` em `sys_prefix` |
| `SCAR_QW4_AGENT_MAX_STRBUF` | `native/include/scar_qw4_agent.h` | C/C++ | Teto `16 MiB` de buffer de string ChatML/SSE |
| `SCAR_QW4_AGENT_DEFAULT_MAX_TOKENS` | `native/include/scar_qw4_agent.h` | C/C++ | Teto padrão `2048u` de tokens gerados por turno agêntico quando `max_tokens` é omitido |
| `SCAR_QW4_POST_TURN_RECONCILE_MAX_TOKENS` | `native/include/scar_qw4_agent.h` | C/C++ | Teto `2560u` de reconciliação pós-turno Regime B (cobrindo turno completo `2048` + `<\|im_end\|>\n`) |
| `scar_qw4_cache_capture_post_turn_ex` | `native/include/scar_qw4_agent.h` | C/C++ | Captura exata Regime A/B (`0.0-ULP` + `tool_calls` + `enable_thinking` + sem poluir hits) |
| `ScarQw4UscarRememberRequest` | `native/include/scar_qw4_agent.h` | C/C++ | Struct de `POST /v1/scar/uscar/remember` |
| `scar_qw4_uscar_remember_request_free` | `native/include/scar_qw4_agent.h` | C/C++ | Liberação com zeroização segura de `ScarQw4UscarRememberRequest` |
| `scar_qw4_parse_uscar_remember_request_json` | `native/include/scar_qw4_agent.h` | C/C++ | Parser estrito allowlist de `/v1/scar/uscar/remember` rejeitando namespace auto-RRR |
| `SCAR_QW4_USCAR_REMEMBER_MAX_BODY_BYTES` | `native/include/scar_qw4_agent.h` | C/C++ | Teto `65536u` de corpo JSON `/v1/scar/uscar/remember` |
| `SCAR_QW4_ADMIN_SMALL_MAX_BODY_BYTES` | `native/include/scar_qw4_agent.h` | C/C++ | Teto `4096u` de corpo JSON admin wipe/cache-clear |
| `scar_qw4_build_sse_chunk_json` | `native/include/scar_qw4_agent.h` | C/C++ | Serializador de chunk SSE OpenAI |
| `scar_qw4_build_sse_usage_chunk_json` | `native/include/scar_qw4_agent.h` | C/C++ | Serializador de chunk final SSE `stream_options.include_usage` (`"choices":[]` + `ScarQw4UsageMetrics`) |
| `SCAR_QW4_SPAN_ROLE_TOOL` | `native/include/scar_qw4_agent.h` | C/C++ | Papel estrutural `1u` de span `role=="tool"` em `ScarQw4PromptSpan` |
| `ScarQw4PromptSpan` | `native/include/scar_qw4_agent.h` | C/C++ | Span estrutural imune a injeção `{byte_lo, byte_hi, span_role, tag}` |
| `scar_qw4_prefix_cache_put_routed` | `native/include/scar_qw4_agent.h` | C/C++ | Inserção LRU RAM+disco em `ScarQw4PrefixCache` chaveada por `(tokens, route_ids_opt, route_tags_opt)` |
| `scar_qw4_prefix_cache_find_longest_routed` | `native/include/scar_qw4_agent.h` | C/C++ | Busca de maior prefixo estrito `memcmp` em `(tokens, route_ids_opt, route_tags_opt)` |
| `scar_qw4_cached_prefill_routed` | `native/include/scar_qw4_agent.h` | C/C++ | Pipeline único de prefill roteado por runs contíguos + `CLEAR_BEFORE`/`SUPERSEDE_BEFORE` + `SCARQW4P v1/v2/v3` |
| `scar_qw4_cache_capture_post_turn_routed` | `native/include/scar_qw4_agent.h` | C/C++ | Captura pós-turno `0.0-ULP` com `(route_ids_opt, route_tags_opt)` e desvio obrigatório a Regime B quando `live_think_touched != 0` |
| `scar_qw4_map_spans_to_token_routes` | `native/include/scar_qw4_agent.h` | C/C++ | Mapeador $\mathcal{O}(n)$ fail-closed de `ScarQw4PromptSpan` para `route_ids[]` + `out_route_tags_opt[]` (`CLEAR_BEFORE`/`SUPERSEDE_BEFORE` + teto `GOAL`) |
| `ScarQw4LiveThinkRouter` | `native/include/scar_qw4_agent.h` | C/C++ | Roteador 2-fases zero-lag one-shot de `ThinkRing` ao vivo (multi-tag safe) |
| `scar_qw4_live_think_router_init` | `native/include/scar_qw4_agent.h` | C/C++ | Inicializador padrão (`starts_in_think=0`) de `ScarQw4LiveThinkRouter` |
| `scar_qw4_live_think_router_advance` | `native/include/scar_qw4_agent.h` | C/C++ | Avanço por token de `ScarQw4LiveThinkRouter` com sinalização `clear_recent_around_step` em `</think>` |
| `scar_qw4_live_think_router_step_token` | `native/include/scar_qw4_agent.h` | C/C++ | Passo roteado com limpeza pré/pós `recent_tokens` em `</think>` |
| `scar_qw4_live_think_router_wipe_ephemeral` | `native/include/scar_qw4_agent.h` | C/C++ | Limpeza condicional idempotente de `ThinkRing` efêmero |
| `SCAR_QW4_SPAN_ROLE_ARTIFACT` | `native/include/scar_qw4_agent.h` | C/C++ | Papel estrutural `2u` de span de ferramenta de arquivo/artefato |
| `SCAR_QW4_SPAN_ROLE_DIAG` | `native/include/scar_qw4_agent.h` | C/C++ | Papel estrutural `3u` de span de ferramenta diagnóstica |
| `SCAR_QW4_SPAN_ROLE_GOAL` | `native/include/scar_qw4_agent.h` | C/C++ | Papel estrutural `4u` de span `user[0]` para `GoalPin` |
| `SCAR_QW4_SPAN_OPT_SPECIALIZE` | `native/include/scar_qw4_agent.h` | C/C++ | Flag `0x01u` habilitando classificação estrutural `ARTIFACT`/`DIAG` |
| `SCAR_QW4_SPAN_OPT_GOAL` | `native/include/scar_qw4_agent.h` | C/C++ | Flag `0x02u` habilitando emissão de span `GOAL` em `user[0]` |
| `scar_qw4_format_chat_prompt_spans_ex` | `native/include/scar_qw4_agent.h` | C/C++ | Formatador ChatML com correlação `tool_call_id`/`name` e emissão de `GOAL`/`ARTIFACT`/`DIAG` |
| `scar_qw4_live_think_router_configure_brake` | `native/include/scar_qw4_agent.h` | C/C++ | Configurador de freio de orçamento `--think-budget` e ciclo circular `<think>` inclusive em `single` |
| `scar_qw4_live_think_router_check_brake` | `native/include/scar_qw4_agent.h` | C/C++ | Detector de disparo de freio `<think>` por orçamento ou ciclo |
| `SCAR_QW4_THINK_OPEN_TAG` | `native/include/scar_qw4_agent.h` | C/C++ | Delimitador canônico `"<think>"` |
| `SCAR_QW4_THINK_OPEN_TAG_LEN` | `native/include/scar_qw4_agent.h` | C/C++ | Comprimento estático `7u` de `SCAR_QW4_THINK_OPEN_TAG` |
| `SCAR_QW4_THINK_CLOSE_TAG` | `native/include/scar_qw4_agent.h` | C/C++ | Delimitador canônico `"</think>"` |
| `SCAR_QW4_THINK_CLOSE_TAG_LEN` | `native/include/scar_qw4_agent.h` | C/C++ | Comprimento estático `8u` de `SCAR_QW4_THINK_CLOSE_TAG` |
| `SCAR_QW4_THINK_CLOSE_MAX_TOKS` | `native/include/scar_qw4_agent.h` | C/C++ | Teto canônico `16u` de tokens injetados ao fechar `</think>\n\n` |
| `SCAR_QW4_THINK_GRACE_MIN_BUDGET` | `native/include/scar_qw4_agent.h` | C/C++ | Orçamento mínimo `64u` para ativar janela suave pré-teto de fechamento em fronteira de cláusula `<think>` |
| `SCAR_QW4_THINK_GRACE_MAX_TOKS` | `native/include/scar_qw4_agent.h` | C/C++ | Teto `48u` tokens da janela suave pré-teto em fronteira de cláusula `<think>` |
| `scar_qw4_tok_ends_clause` | `native/include/scar_qw4_agent.h` | C/C++ | Detector de fronteira de cláusula UTF-8 (`\n`, `.`/`?`/`!` seguido de fim/espaço/fechamento, sem falso positivo em decimais `3.14`) |
| `scar_qw4_live_think_router_lock_closed` | `native/include/scar_qw4_agent.h` | C/C++ | Transição única de travamento (`sdec` reset + `think_closed = think_brake_fired = 1`) em `force_close_think` |
| `scar_qw4_live_think_router_force_close_think` | `native/include/scar_qw4_agent.h` | C/C++ | Injetor determinístico de `</think>\n\n` (fallback `</think>`) com `max_emit_toks` + `batch_uscar_hits` + reset `recent_tokens` |
| `SCAR_QW4_MIN_PREFIX_STRIDE` | `native/include/scar_qw4_agent.h` | C/C++ | Piso canônico `16u` de stride para checkpoints intermediários `SCARQW4P` em disco |
| `SCAR_QW4_DEFAULT_PREFIX_STRIDE` | `native/include/scar_qw4_agent.h` | C/C++ | Stride padrão `4096u` de checkpoints intermediários `SCARQW4P` em disco |
| `scar_qw4_prefix_cache_set_stride` | `native/include/scar_qw4_agent.h` | C/C++ | Configurador fail-closed de stride disk-only em `ScarQw4PrefixCache` |
| `scar_qw4_tool_open_prefix_cache` | `native/tools/scar_qw4_tool_common.h` | C/C++ | Abertura/anexação única de `ScarQw4PrefixCache` (RAM + disco `--state-dir` + stride) |
| `scar_qw4_tool_effective_ring_len` | `native/tools/scar_qw4_tool_common.h` | C/C++ | Resolvedor único de `ring_len` efetivo CLI (`512u` single / `1280u` multi-banco aditivo / preservação de override explícito) |
| `scar_qw4_tool_sync_prefix_after_uscar` | `native/tools/scar_qw4_tool_common.h` | C/C++ | Sincronização única pós-mutação `.uscar v2` (`purge` + `uscar_epoch` + `reset_engine_state` opcional) |
| `scar_qw4_tool_run_auto_rrr_drain` | `native/tools/scar_qw4_tool_common.h` | C/C++ | Orquestrador fail-closed único de dreno `--auto-rrr` (`Biorth -> .uscar v2`) + sincronização de `ScarQw4PrefixCache` (compartilhado por `scar_qw4_infer.c` e `scar_qw4_serve.c`) |
| `scar_qw4_validate_hc_layer_geom` | `native/include/scar_qw4_internal.h` | C/C++/CUDA | Validador único fail-closed de geometria HC4 8-tensores e `hc_count` uniforme (C99, Metal, CUDA) |
| `scar_qw4_validate_dn_layer_geom` | `native/include/scar_qw4_internal.h` | C/C++/CUDA | Validador único fail-closed de presença 9-tensores DeltaNet, exclusão mútua QSA e geometria (C99, Metal, CUDA) |
| `scar_qw4_validate_moe_layer_geom` | `native/include/scar_qw4_internal.h` | C/C++/CUDA | Validador único fail-closed de consistência cruzada MoE gate/slab/shared (C99, Metal, CUDA) |
| `scar_qw4_prefix_cache_put` | `native/include/scar_qw4_agent.h` | C/C++ | Inserção LRU RAM+disco `is_root=0` em `ScarQw4PrefixCache` |
| `ScarQw4TokenDrafter` | `native/include/scar_qw4_agent.h` | C/C++ | Índice rolling dual-hash `O(1)` (`896 KiB`, `prev2` + cadeia 4-hop `prev4`) sem modelo draft |
| `ScarQw4SpecStats` | `native/include/scar_qw4_agent.h` | C/C++ | Telemetria especulativa |
| `scar_qw4_token_drafter_create` | `native/include/scar_qw4_agent.h` | C/C++ | Alocador `896 KiB` `ScarQw4TokenDrafter` |
| `scar_qw4_token_drafter_destroy` | `native/include/scar_qw4_agent.h` | C/C++ | Liberador `ScarQw4TokenDrafter` |
| `scar_qw4_token_drafter_reset` | `native/include/scar_qw4_agent.h` | C/C++ | Reset `O(1)` de `ScarQw4TokenDrafter` (preservando `ssd_stream_mode`) |
| `scar_qw4_token_drafter_set_ssd_mode` | `native/include/scar_qw4_agent.h` | C/C++ | Configurador explícito de modo `MoE-LRU` SSD (`ssd_stream_mode`) em `ScarQw4TokenDrafter` |
| `scar_qw4_token_drafter_push` | `native/include/scar_qw4_agent.h` | C/C++ | Inserção `O(1)` 2-gram+4-gram |
| `scar_qw4_token_drafter_push_batch` | `native/include/scar_qw4_agent.h` | C/C++ | Seed em lote de `ScarQw4TokenDrafter` |
| `scar_qw4_token_drafter_propose` | `native/include/scar_qw4_agent.h` | C/C++ | Proposta determinística de continuações |
| `scar_qw4_live_think_router_step_spec` | `native/include/scar_qw4_agent.h` | C/C++ | Passo especulativo router-safe com dry-run de bancos/freio |
| `scar_qw4_cpu_set_readout_params` | `native/include/scar_qw4_engine.h` | C/C++ | Atualizador em tempo real de `(inv_temp, vacuum_kappa, anti_loop_pen)` no motor Qwen4 C99 |
| `scar_qw4_metal_save_state_file` | `native/include/scar_qw4_engine.h` | `C11/Metal/CUDA` | Ligado via `scar_qw4_agent.h` |
| `scar_qw4_metal_load_state_file` | `native/include/scar_qw4_engine.h` | `C11/Metal/CUDA` | Ligado via `scar_qw4_agent.h` |
| `scar_qw4_validate_qsa_gqa_geom` | `native/include/scar_qw4_engine.h` | `C11/Metal/CUDA` | Validador fail-closed de geometria QSA/GQA (`num_heads`, `kv_heads`, `head_dim`) |

### Estado 2 — Uso Único (`<= 1` uso direto ou `1` TU local, Alvo de Promoção Definido)
| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `scar_qw4_scache_swap_slot_host` | `native/include/scar_qw4_internal.h` | Swap in-place FP32/FP16 + aux de dois slots `ScarRingBank`, `1×` em `scar_qw4_scache_reverse_range_host` |
| `scar_qw4_state_v2_flags_from_cfg` | `native/include/scar_qw4_internal.h` | Derivador `1×` em `scar_qw4_state_bind_init_common` |
| `SCAR_QW4_DISK_PREFIX_CACHE_MAX_MB` | `native/include/scar_qw4_agent.h` | Teto CLI `16384u` MiB para `--disk-cache-mb` em `scar_qw4_tool_common.h` |
| `scar_qw4_think_route_probe_cb` | `native/include/scar_qw4_agent.h` | Callback probe 1× de `scar_qw4_live_think_router_advance` |
| `SCAR_QW4_PREFIX_CACHE_MAX_MB` | `native/include/scar_qw4_agent.h` | Teto CLI `4096u` MiB para `--cache-mb` em `scar_qw4_serve.c` |
| `scar_qw4_validate_deltanet_geom` | `native/include/scar_qw4_engine.h` | Validador GQA DeltaNet (`kd == vd`, `nv % nk == 0`), `1×` em `scar_qw4_validate_dn_layer_geom` (unificado C99+Metal+CUDA) |

### Estado 3 — Dívida DRY Aberta
- **0 itens.**
