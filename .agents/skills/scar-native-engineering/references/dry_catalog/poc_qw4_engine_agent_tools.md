# Catálogo DRY — PoC Qwen4 (Paper 2b) — `scar_qw4_engine.h`

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `POC3`** · **`124` Estado 1 + `1` Estado 2 = `125` símbolos (`0` Estado 3)**

### Estado 1 — Canônico Compartilhado (`>= 2` usos ativos)

| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `scar_qw4_build_causal_fact_targets_f32` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Síntese causal de alvos por média-sufixo linear + teto RMS trust-region |
| `scar_qw4_gqa_lift_kv_to_d_f32` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Elevação adjunta GQA `(k_ev, v_ev) -> (q_D, y_D)` normalizada `2^E` |
| `scar_qw4_drain_biorth_ring_to_uscar` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Helper único de drain Biorth -> `.uscar v2` + proteção full-store |
| `ScarQw4CudaEngine` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Handle opaco do motor NVIDIA CUDA residente em HBM |
| `ScarQw4CudaStats` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++/CUDA | Telemetria de dispositivo/VRAM do motor CUDA |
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
| `scar_qw4_cpu_set_readout_params` | `native/include/ai/poc/scar_qw4_engine.h` | C/C++ | Atualizador em tempo real de `(inv_temp, vacuum_kappa, anti_loop_pen)` no motor Qwen4 C99 |
| `scar_qw4_metal_save_state_file` | `native/include/ai/poc/scar_qw4_engine.h` | `C11/Metal/CUDA` | Ligado via `scar_qw4_agent.h` |
| `scar_qw4_metal_load_state_file` | `native/include/ai/poc/scar_qw4_engine.h` | `C11/Metal/CUDA` | Ligado via `scar_qw4_agent.h` |
| `scar_qw4_validate_qsa_gqa_geom` | `native/include/ai/poc/scar_qw4_engine.h` | `C11/Metal/CUDA` | Validador fail-closed de geometria QSA/GQA (`num_heads`, `kv_heads`, `head_dim`) |

### Estado 2 — Uso Único em Header/Shader Compartilhado (`<= 1` consumidor ativo)

| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `scar_qw4_validate_deltanet_geom` | `native/include/ai/poc/scar_qw4_engine.h` | Validador GQA DeltaNet (`kd == vd`, `nv % nk == 0`), `1×` em `scar_qw4_validate_dn_layer_geom` (unificado C99+Metal+CUDA) |

### Estado 3 — Dívida DRY Aberta

- **0 itens.**
