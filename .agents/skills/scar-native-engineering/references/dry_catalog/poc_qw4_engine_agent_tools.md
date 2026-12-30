# Catálogo DRY — PoC Qwen4 (Paper 2b) — `scar_qw4_engine.h`, `scar_qw4_agent.h` & `scar_qw4_tool_common.h`

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `POC3`** · **`244` Estado 1 + `4` Estado 2 = `248` símbolos (`0` Estado 3)**

### Estado 1 — Canônico Compartilhado (`>= 2` usos ativos)

| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `scar_qw4_build_causal_fact_targets_f32` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Síntese causal de alvos por média-sufixo linear + teto RMS trust-region |
| `scar_qw4_gqa_lift_kv_to_d_f32` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Elevação adjunta GQA `(k_ev, v_ev) -> (q_D, y_D)` normalizada `2^E` |
| `scar_qw4_drain_biorth_ring_to_uscar` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Helper único de drain Biorth -> `.uscar v2` + proteção full-store |
| `ScarQw4CudaEngine` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Handle opaco do motor NVIDIA CUDA residente em HBM |
| `ScarQw4CudaStats` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Telemetria de dispositivo/VRAM do motor CUDA |
| `scar_qw4_backend_init_cuda` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++/CUDA | Inicializador de vtable `ScarQw4BackendOps` para `ScarQw4CudaEngine` |
| `scar_qw4_cuda_is_available` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Sondagem de dispositivo NVIDIA CUDA ativo |
| `scar_qw4_cuda_block_gemv_f32` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Block-GEMV `SC2DSCAR v2` standalone em CUDA |
| `scar_qw4_cuda_open` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Abertura fail-closed + upload HBM em chunks 64 MiB |
| `scar_qw4_cuda_close` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Liberação completa de buffers CUDA, pinned host & mmaps |
| `scar_qw4_cuda_reset_state` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Reset O(1) de estado recorrente CUDA |
| `scar_qw4_cuda_clear_recent_tokens` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Limpeza exclusiva do anel anti-loop em CUDA |
| `scar_qw4_cuda_get_info` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Consulta `ScarQw4ModelInfo` do motor CUDA |
| `scar_qw4_cuda_state_bytes` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Bytes persistentes O(1) do motor CUDA |
| `scar_qw4_cuda_get_stats` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Consulta `ScarQw4CudaStats` |
| `scar_qw4_cuda_get_bpe` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | View `SCARBPE1` associada ao motor CUDA |
| `scar_qw4_cuda_step_token_ex` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Passo single-token Zero-Sync com flags em CUDA |
| `scar_qw4_cuda_step_token` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Passo single-token padrão em CUDA |
| `scar_qw4_cuda_prefill_tokens` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Prefill em lotes `B <= 128` Zero-Sync em CUDA |
| `scar_qw4_cuda_gdpr_wipe_0x00` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Apagamento cirúrgico `< 1 ms` GDPR `0x00` host+VRAM |
| `scar_qw4_cuda_uscar_remember_tokens` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Cunhagem Online RRR `.uscar v2` + sync HBM em CUDA |
| `scar_qw4_cuda_uscar_drain_biorth` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Drain Biorth -> `.uscar v2` + sync HBM em CUDA |
| `scar_qw4_cuda_uscar_get_stats` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Estatísticas `.uscar v2` no motor CUDA |
| `scar_qw4_cuda_set_readout_params` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Ajuste dinâmico de `inv_temp`/`vacuum_kappa`/`anti_loop_pen` CUDA |
| `scar_qw4_cuda_state_geom_hash` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Hash geométrico cross-backend `SCARQW4S v1/v2` em CUDA |
| `scar_qw4_cuda_uscar_fingerprint` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Fingerprint `.uscar v2` em CUDA |
| `scar_qw4_cuda_state_snapshot_bytes` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Tamanho exato de snapshot `SCARQW4S v1/v2` em CUDA |
| `scar_qw4_cuda_save_state_mem` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Snapshot binário `SCARQW4S v1/v2` em RAM via D2H staging |
| `scar_qw4_cuda_load_state_mem` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Restauração transacional `SCARQW4S v1/v2` em RAM via H2D staging |
| `scar_qw4_cuda_save_state_file` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Snapshot binário atômico `SCARQW4S v1/v2` em disco em CUDA |
| `scar_qw4_cuda_load_state_file` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Restauração transacional `SCARQW4S v1/v2` de disco em CUDA |
| `scar_qw4_cuda_spec_verify_tokens` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Verificação especulativa sequencial early-exit em CUDA delegando a `scar_qw4_spec_verify_seq_cb` |
| `scar_qw4_cuda_collect_calib_stats` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Coletor empírico `SCARQW4C` Zero-Sync `2^E` em CUDA |
| `scar_qw4_metal_is_available` | `native/include/ai/poc/scar_qw4_engine.h` | `C/ObjC++` | API pública de disponibilidade Metal do motor PoC Qw4 (`libscar_qw4_metal`) |
| `ScarQw4EngineConfig` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Configuração pública unificada dos motores Qwen4-SCache C99, Apple Metal Zero-Copy e CUDA |
| `ScarQw4ModelInfo` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Metadados públicos de topologia (DeltaNet, SCache MH, MoE, HC, PLE, `.uscar v2`) dos motores Qwen4-SCache |
| `ScarQw4StepMetrics` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Telemetria pública por token (`chosen_token`, `is_vacuum`, `uscar_hits`, `delta_bytes == 0`, `uint64_t step_idx`) |
| `scar_qw4_default_engine_config` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Inicializador canônico de `ScarQw4EngineConfig` |
| `scar_qw4_validate_readout_params` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Validador fail-closed único de `(inv_temp > 0, vacuum_kappa, anti_loop_pen)` |
| `scar_qw4_validate_engine_config` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Validador fail-closed único de `ScarQw4EngineConfig` |
| `scar_qw4_validate_final_hc` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Validador fail-closed único de `hyper_connection_mixer` raiz (`FINAL_HC`) vs `final_norm` |
| `scar_qw4_decode_engram_reader_step_f32` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Decodificador O(1) único de passo `SCARENG1` (1 checagem `use_cache`/token) |
| `scar_qw4_cpu_block_gemv_f32` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Block-GEMV ortogonal-adjunto de referência C99 sobre `SC2DSCAR v2` estendido |
| `scar_qw4_cpu_open` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Abertura fail-closed do motor C99 Qwen4-SCache |
| `SCAR_QW4_STEP_SKIP_READOUT` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Flag `0x0001u` para pular `lm_head` + sampler em tokens intermediários de prefill preservando estado $\mathcal{O}(1)$ idêntico |
| `scar_qw4_cpu_step_token_ex` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Passo $\mathcal{O}(1)$ C99 com flags (`SCAR_QW4_STEP_SKIP_READOUT`) |
| `scar_qw4_cpu_prefill_tokens` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Prefill em lote C99 atômico |
| `scar_qw4_cpu_step_token` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Passo $\mathcal{O}(1)$ por token do motor C99 Qwen4-SCache |
| `scar_qw4_cpu_close` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Encerramento seguro do motor C99 Qwen4-SCache |
| `scar_qw4_cpu_clear_recent_tokens` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Limpeza O(1) exclusiva do anel anti-loop recente C99 (preserva SCache/DeltaNet/PLE/step_idx) |
| `scar_qw4_cpu_state_snapshot_bytes` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Consulta de tamanho exato 64B-alinhado de snapshot `SCARQW4S` C99 |
| `scar_qw4_cpu_save_state_mem` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Serialização $\mathcal{O}(1)$ em RAM de estado C99 |
| `scar_qw4_cpu_load_state_mem` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Restauração transacional $\mathcal{O}(1)$ de snapshot `SCARQW4S` em C99 |
| `scar_qw4_cpu_save_state_file` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Exportação atômica em disco `.qw4state` C99 |
| `scar_qw4_cpu_load_state_file` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Carga segura (`O_NOFOLLOW`) de arquivo `.qw4state` C99 |
| `scar_qw4_metal_open` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Abertura multi-window Zero-Copy do motor Apple Metal Qwen4-SCache |
| `scar_qw4_metal_step_token_ex` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Passo $\mathcal{O}(1)$ Metal com flags (`SCAR_QW4_STEP_SKIP_READOUT`) |
| `scar_qw4_metal_prefill_tokens` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Prefill em lote Metal (`B <= 128`, weight-reuse GEMM + Zero-Sync indirect MoE + overlap Hit/Miss LRU) |
| `scar_qw4_metal_step_token` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Passo Zero-Sync (1 `MTLCommandBuffer`/token) do motor Metal Qwen4-SCache |
| `scar_qw4_metal_close` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Encerramento Law-10 ARC do motor Metal Qwen4-SCache |
| `scar_qw4_metal_clear_recent_tokens` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Limpeza O(1) exclusiva do anel anti-loop recente Metal (preserva SCache/DeltaNet/PLE/step_idx) |
| `scar_qw4_metal_state_snapshot_bytes` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Consulta de tamanho exato 64B-alinhado de snapshot `SCARQW4S` Metal |
| `scar_qw4_metal_save_state_mem` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Serialização $\mathcal{O}(1)$ em RAM de estado Metal (`@autoreleasepool` + guarda `state_poisoned`) |
| `scar_qw4_metal_load_state_mem` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Restauração transacional $\mathcal{O}(1)$ em Metal (cross-backend C99 $\leftrightarrow$ Metal) |
| `ScarQw4MetalLruStats` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Telemetria transparente de Modo Budgeted MoE Expert LRU (`enabled`, `wired_zc_bytes`, `pool_bytes`, `pool_slots`, `hits/misses/evictions`) |
| `scar_qw4_metal_get_lru_stats` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Consulta de estatísticas do Budgeted MoE Expert LRU Metal |
| `scar_qw4_metal_block_gemv_f32` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Block-GEMV Metal standalone sobre `SC2DSCAR v2` estendido |
| `scar_qw4_cpu_state_geom_hash` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Consulta ao vivo do `model_geom_hash` (incl. `.uscar v2`) no motor C99 |
| `scar_qw4_cpu_uscar_fingerprint` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Consulta ao vivo do fingerprint 64-bit `.uscar v2` no motor C99 |
| `scar_qw4_metal_state_geom_hash` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Consulta ao vivo do `model_geom_hash` (incl. `.uscar v2`) no motor Metal |
| `scar_qw4_metal_uscar_fingerprint` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Consulta ao vivo do fingerprint 64-bit `.uscar v2` no motor Metal |
| `SCAR_QW4_STEP_MUTE_USCAR` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Flag `0x0002u` que silencia `.uscar v2` durante captura Online RRR |
| `scar_qw4_validate_uscar_remember_args` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Validador fail-closed de `uscar_remember_tokens` |
| `SCAR_QW4_STEP_ROUTE_SHIFT` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Shift `8u` do campo `write_bank` em `step_flags` |
| `SCAR_QW4_STEP_ROUTE_MASK` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Máscara `0x0F00u` do campo `write_bank` em `step_flags` |
| `SCAR_QW4_STEP_KNOWN_MASK` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Máscara `0x0F03u` de bits conhecidos em `step_flags` |
| `scar_qw4_step_flags_route_bank` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Extrator canônico de `write_bank` em `step_flags` |
| `scar_qw4_step_flags_pack_route_bank` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Empacotador simétrico `(bank << SCAR_QW4_STEP_ROUTE_SHIFT) & SCAR_QW4_STEP_ROUTE_MASK` |
| `scar_qw4_validate_ring_banks` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Validador único fail-closed de partição `ScarRingBank` (`K=1 => PROMOTE`, ordem canônica, `persisted`, `min_prom_cap`, `min_prom_evict_step`) |
| `scar_qw4_validate_bank_clear_mask` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Validador único fail-closed de `bank_clear_mask` preservando invariantes `SCARQW4S v1` em `K=1` |
| `scar_qw4_validate_step_flags_ex` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Validador fail-closed de `step_flags` + `route_bank < num_banks` |
| `scar_qw4_validate_prefill_args_ex` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Pré-validador atômico de prefill com `num_banks` |
| `scar_qw4_cpu_bank_clear_mask` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Limpeza seletiva O(1) de bancos `ScarRingBank` C99 |
| `scar_qw4_metal_bank_clear_mask` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Limpeza seletiva O(1) de bancos `ScarRingBank` Metal |
| `scar_qw4_cuda_bank_clear_mask` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Limpeza seletiva O(1) de bancos `ScarRingBank` CUDA |
| `SCAR_QW4_BANK_NONE` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Sentinela `0xFFu` de papel de banco ausente em `ScarQw4RingBankRoles` |
| `ScarQw4RingProfile` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Enum canônico de perfis `ScarRingBank` (`SINGLE`/`THINK`/`AGENT`/`AGENT_PRO`) |
| `ScarQw4RingBankRoles` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Papéis estruturais `{ctx_bank, tool_bank, diag_bank, goal_bank, think_bank, has_supersede, goal_cap}` derivados de `ScarQw4RingBankSpec[]` |
| `scar_qw4_parse_ring_profile_str` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Parser fail-closed de `--ring-profile single\|think\|agent\|agent-pro` |
| `scar_qw4_apply_ring_profile` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Aplicador transacional floor+slack-shave de partição `ScarRingBank` |
| `scar_qw4_ring_bank_roles` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Resolvedor único de `ScarQw4RingBankRoles` |
| `scar_qw4_ring_profile_name_from_banks` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Rotulador canônico `single\|think\|agent\|agent-pro\|custom` para `/health` e banner |
| `scar_qw4_banks_have_flag` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Predicado único de presença de flag de política em `ScarQw4RingBankSpec[]` |
| `scar_qw4_banks_have_supersede` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Predicado único multi-banco (`num_banks >= 2u`) de plano `ring_tag` `SUPERSEDE` (evita deriva single-bank em C99/Metal/CUDA) |
| `scar_qw4_validate_bank_set_tag` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Validador único fail-closed de `bank_set_tag` |
| `scar_qw4_validate_route_step` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Validador per-token fail-closed de `(raw_route, tag)` sem alocação |
| `scar_qw4_validate_route_ids_ex` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Validador único fail-closed de `(route_ids, route_tags)` com fronteiras `CLEAR_BEFORE`/`SUPERSEDE_BEFORE` |
| `scar_qw4_cpu_bank_set_tag` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Setter/supersede O(1) de tag `ArtifactRing` C99 |
| `scar_qw4_metal_bank_set_tag` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Setter/supersede O(1) de tag `ArtifactRing` Metal |
| `scar_qw4_cuda_bank_set_tag` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Setter/supersede O(1) Zero-Sync de tag `ArtifactRing` CUDA |
| `scar_qw4_detect_recent_cycle` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Detector determinístico de período de ciclo `1..16` no anel circular `recent_tokens` + `loop_next_tok` |
| `SCAR_QW4_THINK_MDL_P1_MIN_REPS` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Piso canônico `8u` de repetições consecutivas `p=1` para disparo do freio MDL `<think>` |
| `SCAR_QW4_THINK_MDL_MIN_SPAN` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Span mínimo canônico `24u` tokens (`r*p >= 24`) para disparo do freio MDL `<think>` |
| `SCAR_QW4_THINK_MDL_MIN_REPS` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Repetições mínimas canônicas `3u` (`r >= 3`) para disparo do freio MDL `<think>` |
| `scar_qw4_detect_think_loop_mdl` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Detector determinístico MDL anti-falso-positivo de loop `<think>` (`p=1 r>=8`; `p∈[2..16] r>=3 && r*p>=24`, `r_need*p <= rlen`) |
| `scar_qw4_reactive_pen_f32` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Calculadora única de penalidade de repulsão reativa em ciclo |
| `scar_qw4_cpu_uscar_remember_tokens` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Captura e gravação de cartucho `.uscar v2` C99 com zeroização `scar_secure_zero_mem` |
| `scar_qw4_cpu_uscar_drain_biorth` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Drenagem Online RRR `Biorth -> .uscar v2` C99 |
| `scar_qw4_cpu_uscar_get_stats` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Consulta de estatísticas `.uscar v2` C99 |
| `scar_qw4_metal_uscar_remember_tokens` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Captura e gravação de cartucho `.uscar v2` Metal com zeroização `scar_secure_zero_mem` |
| `scar_qw4_metal_uscar_drain_biorth` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Drenagem Online RRR `Biorth -> .uscar v2` Metal |
| `scar_qw4_metal_uscar_get_stats` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Consulta de estatísticas `.uscar v2` Metal |
| `scar_qw4_validate_spec_verify_args` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Validador fail-closed de `spec_verify_tokens` rejeitando `SKIP_READOUT` |
| `scar_qw4_spec_verify_seq_cb` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Verificador sequencial early-exit único (`C99` + `CUDA` + fallback `Metal`) |
| `scar_qw4_cpu_spec_verify_tokens` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Verificação especulativa C99 |
| `scar_qw4_metal_spec_verify_tokens` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Verificação especulativa Zero-SCache-Clone Metal (`scar_qw4_metal.mm` + `scar_qw4_agent.h`) |
| `scar_qw4_metal_set_readout_params` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Atualização readout-only `Tsallis-1.5`/vácuo/anti-loop em Metal (`scar_qw4_metal.mm` + `scar_qw4_agent.h`) |
| `SCAR_QW4_MOE_LRU_FORCE_OFF` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Sentinela `-1` de `ScarQw4EngineConfig.moe_lru_budget_mb` forçando Full-ZC (sobrescreve `SCAR_METAL_MOE_LRU_BUDGET_MB`) |
| `SCAR_QW4_MOE_LRU_MAX_BUDGET_MB` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Teto canônico `1048576` MiB (`1 TiB`) de `ScarQw4EngineConfig.moe_lru_budget_mb` e `--moe-lru-mb` |
| `scar_qw4_cpu_collect_calib_stats` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Coletor empírico `SCARQW4C` C99 |
| `scar_qw4_metal_collect_calib_stats` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Coletor empírico `SCARQW4C` Zero-Sync Metal (`scar_qw4_metal.mm` + `scar_qw4_agent.h`) |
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
| `scar_qw4_live_think_router_step_spec` | `native/include/ai/poc/scar_qw4_agent.h` | C/C++ | Passo especulativo router-safe com dry-run de bancos/freio |
| `scar_qw4_cpu_set_readout_params` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Atualizador em tempo real de `(inv_temp, vacuum_kappa, anti_loop_pen)` no motor Qwen4 C99 |
| `scar_qw4_metal_save_state_file` | `native/include/ai/poc/scar_qw4_engine.h` | `C11/Metal/CUDA` | Ligado via `scar_qw4_agent.h` |
| `scar_qw4_metal_load_state_file` | `native/include/ai/poc/scar_qw4_engine.h` | `C11/Metal/CUDA` | Ligado via `scar_qw4_agent.h` |
| `scar_qw4_validate_qsa_gqa_geom` | `native/include/ai/poc/scar_qw4_engine.h` | `C11/Metal/CUDA` | Validador fail-closed de geometria QSA/GQA (`num_heads`, `kv_heads`, `head_dim`) |

### Estado 2 — Uso Único em Header/Shader Compartilhado (`<= 1` consumidor ativo)

| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `SCAR_QW4_DISK_PREFIX_CACHE_MAX_MB` | `native/include/ai/poc/scar_qw4_agent.h` | Teto CLI `16384u` MiB para `--disk-cache-mb` em `scar_qw4_tool_common.h` |
| `SCAR_QW4_PREFIX_CACHE_MAX_MB` | `native/include/ai/poc/scar_qw4_agent.h` | Teto CLI `4096u` MiB para `--cache-mb` em `scar_qw4_serve.c` |
| `scar_qw4_validate_deltanet_geom` | `native/include/ai/poc/scar_qw4_engine.h` | Validador GQA DeltaNet (`kd == vd`, `nv % nk == 0`), `1×` em `scar_qw4_validate_dn_layer_geom` (unificado C99+Metal+CUDA) |
| `ScarQw4ToolEmitTokFn` | `native/tools/poc/scar_qw4_tool_common.h` | Callback typedef 1× de `ScarQw4ToolGenParams.on_token` em `scar_qw4_tool_common.h` |

### Estado 3 — Dívida DRY Aberta

- **0 itens.**
