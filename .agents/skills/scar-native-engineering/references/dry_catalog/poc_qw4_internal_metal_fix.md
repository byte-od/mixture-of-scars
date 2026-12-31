# Catálogo DRY — PoC Qwen4 (Paper 2b) — `scar_qw4_internal.h` & `scar_qw4_math.inc` (GPU ABI)

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `POC4`** · **`100` Estado 1 + `6` Estado 2 = `106` símbolos (`0` Estado 3)**

### Estado 1 — Canônico Compartilhado (`>= 2` usos ativos)

| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `scar_qw4_wfast_surp_f64` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Surpresa Pitagórica `W_fast` single-pass em hardware-FP64 (`[0, 1]`, overflow/underflow-safe sem 2º pass `amax+ldexp`, C99 == CUDA) |
| `scar_qw4_biorth_try_decode_f16_f32` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Decodificador único Law-7 fail-closed de elemento `2^E`-FP16 Biorth rejeitando raw NaN/Inf e overflow pós-decode (C99 == CUDA, pure-reg Law-6 safe) |
| `scar_qw4_biorth_pair_cos_f64` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Cosseno unitário FP64 Law-7 fail-closed (FP32 / `BIORTH_FP16`, `gram_c0..hd`) compartilhado por C99 e CUDA Local-16 Biorth |
| `SCAR_QW4_ELEM_MODE_RMS_2E` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `0u` de `k_qw4_elem_op` (`2^E` RMS) |
| `SCAR_QW4_ELEM_MODE_C1_GATE_MUL` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `1u` de `k_qw4_elem_op` (porta $C^1$ MoE) |
| `SCAR_QW4_ELEM_MODE_RES_ADD` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `2u` de `k_qw4_elem_op` (soma residual HC) |
| `SCAR_QW4_ELEM_MODE_MOE_ACCUM` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `3u` de `k_qw4_elem_op` (acumulação Top-K + shared) |
| `SCAR_QW4_ELEM_MODE_HC_COLLAPSE` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `4u` de `k_qw4_elem_op` (colapso médio HC) |
| `SCAR_QW4_ELEM_MODE_SCACHE_FINISH` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `5u` de `k_qw4_elem_op` (injeção `.uscar` + porta Q) |
| `SCAR_QW4_ELEM_MODE_HC_CONTRACT` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `6u` de `k_qw4_elem_op` (contração $2^E$ HC) |
| `SCAR_QW4_ELEM_MODE_QSA_DEINTERLEAVE` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `7u` de `k_qw4_elem_op` (deinterleave Q+gate) |
| `SCAR_QW4_ELEM_MODE_USCAR_CAP_OBS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `8u` de `k_qw4_elem_op` (captura Online RRR) |
| `SCAR_QW4_ELEM_MODE_DN_PREP_QK` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `9u` de `k_qw4_elem_op` (normalização `SatL2` Q/K + `rsqrt(kd)` DeltaNet hoisted) |
| `SCAR_QW4_ELEM_MODE_SCACHE_PREP_Q_SO2` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `10u` de `k_qw4_elem_op` (empacotamento + rotação `SO(2)` de `Q` em `d_work_d` preservando `q_raw`) |
| `scar_core_qw4_pack_rms_aux0` | `native/include/ai/poc/scar_qw4_math.inc` | All | Empacotador retrocompatível `(has_w, skip_rms, apply_z_gate, row_stride)` em `ep.aux0` |
| `scar_core_qw4_rms_aux0_has_w` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator `has_w` de `ep.aux0` |
| `scar_core_qw4_rms_aux0_skip_rms` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator `skip_rms` de `ep.aux0` |
| `scar_core_qw4_rms_aux0_apply_z_gate` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator `apply_z_gate` de `ep.aux0` |
| `scar_core_qw4_rms_aux0_row_stride` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator `row_stride` explícito por token de `ep.aux0` |
| `SCAR_QW4_ENGRAM_FLAG_HAS_CONV` | `native/include/ai/poc/scar_qw4_math.inc` | All | Bit `0x01u` de `ScarGpuEngramFuseParams.flags` |
| `SCAR_QW4_ENGRAM_FLAG_HAS_NORM_KEY` | `native/include/ai/poc/scar_qw4_math.inc` | All | Bit `0x02u` de `ScarGpuEngramFuseParams.flags` |
| `SCAR_QW4_ENGRAM_FLAG_HAS_NORM_QUERY` | `native/include/ai/poc/scar_qw4_math.inc` | All | Bit `0x04u` de `ScarGpuEngramFuseParams.flags` |
| `SCAR_QW4_ENGRAM_FLAG_HAS_NORM_CONV` | `native/include/ai/poc/scar_qw4_math.inc` | All | Bit `0x08u` de `ScarGpuEngramFuseParams.flags` |
| `SCAR_QW4_ENGRAM_FLAG_BATCH_CONV_ONLY` | `native/include/ai/poc/scar_qw4_math.inc` | All | Bit `0x10u` de `ScarGpuEngramFuseParams.flags` para Fase 2 causal stackless em lote `k_qw4_engram_fuse` |
| `scar_qw4_validate_and_build_routed_slot` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Validador Law-1 e construtor único de `ScarGpuMoeExpertSlot` |
| `SCAR_METAL_MOE_MAX_POOLS` | `native/include/ai/poc/scar_qw4_internal.h` | ObjC++ | Teto canônico `4u` de buffers de pool GPU Multi-Pool S3-FIFO MoE (`<= 4 × 2 GiB`) |
| `ScarJsonCursor` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Cursor do micro-lexer RFC-8259 |
| `scar_json_skip_ws` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Avanço de espaços RFC-8259 sobre `ScarJsonCursor` |
| `scar_json_parse_string` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Parser de string JSON com decodificação UTF-8/surrogates e modo NUL-safe (`allow_nul`) |
| `scar_json_parse_u64` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Parser overflow-safe de inteiro JSON `uint64_t` |
| `scar_json_parse_f64` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Parser finito RFC-8259 `double` sobre `ScarJsonCursor` |
| `scar_json_parse_bool` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Parser de booleano JSON (`true`/`false`) |
| `scar_json_parse_null` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Parser de literal JSON `null` sobre `ScarJsonCursor` |
| `scar_json_skip_value` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Skipper recursivo com limite de profundidade `<= 32` sobre `ScarJsonCursor` |
| `scar_json_escape_bytes` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Escapador RFC-8259 de bytes UTF-8 para interior de string JSON |
| `ScarQw4StateLayerBind` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Adapter interno de ponteiros por camada |
| `ScarQw4StateEngineBind` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Adapter interno de estado global compartilhado por C99 (`dn_state_transposed=1`) e Metal (`0`) |
| `scar_qw4_state_calc_total_bytes` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Calculadora 64B-alinhada overflow-safe do tamanho exato de snapshot `SCARQW4S` |
| `scar_qw4_state_pack_mem` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Serializador único `SCARQW4S` com transposição `[nv,vd,kd]->[nv,kd,vd]` e auto-validação |
| `scar_qw4_state_unpack_mem` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Desserializador único transacional 2-fases fail-closed `SCARQW4S` |
| `scar_qw4_state_save_file_bind` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Escritor atômico (`scar_write_buffer_atomic`, zero `O_TRUNC`) de arquivo `.qw4state` |
| `scar_qw4_state_load_file_bind` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Leitor `O_NOFOLLOW` + `S_ISREG` + `read()` exato (zero `SIGBUS`) de arquivo `.qw4state` |
| `scar_qw4_state_compute_geom_hash` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Fingerprint FNV1a-64 de pesos + geometria + dinâmica + `uscar_fingerprint` |
| `scar_json_parse_i64` | `native/include/ai/poc/scar_qw4_internal.h` | `C11/C++20` | Parser overflow-safe JSON `int64_t` em `scar_safetensors.c` |
| `SCAR_QW4_MIN_RING_LEN` | `native/include/ai/poc/scar_qw4_math.inc` | All | Piso canônico `4u` da capacidade do `SlidingRing` SCache Qw4 |
| `SCAR_QW4_MAX_RING_LEN` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto canônico `2048u` da capacidade do `SlidingRing` SCache Qw4 |
| `SCAR_QW4_MAX_BIORTH_SLOTS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto canônico `512u` da roda dupla biortogonal SCache Qw4 (Wave L1 Local-16, zero G^{-1}) |
| `SCAR_QW4_MAX_HEAD_DIM` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto canônico `1024u` de `head_dim` QSA/SCache GQA |
| `scar_qw4_validate_routed_expert_proj_dims` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Validador único independente de ordem `[2*moe_inter, D]` / `[D, moe_inter]` de especialistas roteados |
| `scar_qw4_validate_shared_expert_proj_dims` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Validador único independente de ordem `[sh_inter, D]` / `[D, sh_inter]` |
| `scar_qw4_validate_shared_expert_blob_ex` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Validador Law-1 de blobs `shared_expert` com `allow_legacy_v1_src` para transcodificação offline `--from-qw4` |
| `scar_qw4_validate_shared_expert_blob` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Wrapper runtime `allow_legacy_v1_src=0` sobre `scar_qw4_validate_shared_expert_blob_ex` (`scar_rank <= 64`, `nt > 0`, `*io_sh_inter`) |
| `scar_qw4_validate_ple_layer_geom` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Validador Law-1 único da subcamada PLE/Engram (`key/val/conv1d/norms` vs `ScarEngramHeaderV1`) |
| `ScarQw4ScacheLayerSizes` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Tamanhos overflow-safe de buffers O(1) `SCache MH` |
| `scar_qw4_calc_scache_layer_sizes` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Calculador único de buffers O(1) `SCache MH` |
| `scar_qw4_state_bind_init_common` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Inicializador único de `ScarQw4StateEngineBind` |
| `scar_qw4_write_bank_specs_to_meta` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Escritor único do espelho `bank_spec[0..nb-1]` em `d_sc_meta` |
| `scar_qw4_scache_clear_banks_host` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Limpeza seletiva O(1) host/UMA de `ScarRingBank` |
| `scar_qw4_should_dispatch_biorth` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Guarda única de despacho `6b` cobrindo `PROMOTE` e transbordo `FREEZE_ONCE -> Bank 0` |
| `scar_qw4_scache_reverse_range_host` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Reversor in-place zero-scratch de faixa de slots `ScarRingBank` |
| `scar_qw4_scache_compact_remove_tag_host` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Compactação cronológica zero-scratch 3-reversões por `ring_tag` |
| `scar_qw4_init_gpu_sample_params` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Construtor único de `ScarGpuQw4SampleParams` (incl. `auto_cap_gain` + detecção reativa de ciclo) |
| `scar_qw4_build_block_gemv_params` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Wrapper único PoC sobre `scar_sci2d_build_block_gemv_params` aplicando `scar_core_qw4_codec_enabled` fail-closed (C99, Metal, CUDA, Convert) |
| `scar_qw4_calc_drain_ring_sizes` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Calculadora overflow-safe única de tamanho do anel drain `Biorth -> .uscar v2` |
| `scar_qw4_calc_work_sc_bytes` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Calculadora overflow-safe única de `d_work_sc` (incl. `s_attn_stash` + `surp_stash` + `chunk_stash` + cauda 16B `wfast_{ku,pred,flags}`, zero `d_L_h`) |
| `scar_qw4_calc_uscar_scratch_bytes` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Calculadora overflow-safe única de `d_uscar_q`/`d_uscar_tmp` (`(max_sc_n_q + 1) * d_model + max_sc_n_q` floats incluindo cauda `g_u(hq)`, C99 + Metal + CUDA) |
| `scar_qw4_init_scache_finish_params` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Construtor único de `ScarGpuQw4ElemParams` para `SCAR_QW4_ELEM_MODE_SCACHE_FINISH` (Metal + CUDA + testes) |
| `scar_qw4_init_uscar_cap_obs_params` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Construtor único de `ScarGpuQw4ElemParams` para `SCAR_QW4_ELEM_MODE_USCAR_CAP_OBS` (Metal + CUDA + testes) |
| `scar_qw4_populate_gpu_step_metrics` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Preenchedor único de `ScarQw4StepMetrics` a partir dos buffers de telemetria GPU |
| `scar_qw4_uscar_refresh_hdr` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Atualização CRC32-verificada de `UScarHeaderV2` em `MAP_SHARED` |
| `scar_qw4_uscar_plan_capture` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Planejador único de captura Online RRR `(r_use, max_obs, stride)` |
| `scar_qw4_uscar_mint_from_cap_rows` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Unpack + causal targets + `uscar_v2_mint_rrr_cartridge` + refresh + `scar_secure_zero_mem` |
| `scar_qw4_unit_row_2e_knorm_f32` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Normalização unitária `2^E` host retornando `knorm_u32` empacotado 32-bit sem clamp `FLT_MAX` |
| `scar_qw4_raw_f16_matvec` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Matvec FP16 bruto com acumulação FP64 |
| `scar_qw4_moe_route_topk_tsallis15_f32` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Roteador MoE Top-K + `Tsallis-1.5` (`scar_qw4_engine_cpu.c` + sondas QMC `scar_qw4_convert.c`) |
| `scar_qw4_init_model_info_base` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Inicializador base único de `ScarQw4ModelInfo` em `scar_qw4_{cpu,metal,cuda}_open` |
| `scar_qw4_validate_collect_calib_args` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Validador fail-closed de `collect_calib_stats` |
| `scar_qw4_calib_sq_to_rms_f32` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Conversor fail-closed `sqrt(sq_sum * inv_n)` -> `float >= 0` |
| `scar_qw4_calib_mass_to_f32` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Conversor fail-closed `mass_d` -> `float >= 0` |
| `scar_qw4_finalize_calib_2e_host` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Finalizador alignment-safe `2^E` `(m, e) -> (gu_col_rms, exp_mass)` |
| `scar_qw4_calc_full_zc_rwss_thresh_bytes` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Limiar overflow-safe `87.5%` RWSS (`(rwss/8)*7`) compartilhado por auto Full-ZC e `scar_qw4_calc_moe_lru_auto_cap_bytes` |
| `scar_qw4_calc_os_headroom_bytes` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Reserva conservadora de OS/scratch `min(512 MiB, rwss/16)` compartilhada por `scar_qw4_calc_moe_lru_auto_cap_bytes` e `scar_qw4_metal.mm` |
| `scar_qw4_calc_moe_lru_auto_cap_bytes` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Calculadora única de folga GPU (`70%` RWSS sob `F_NOCACHE`, `55%` fallback, `87.5%` Full-ZC) |
| `scar_qw4_calc_s3fifo_caps` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Dimensionador único de filas `S3-FIFO-MoE` (`10%` `< 256` slots, `20%` `>= 256` slots, `2x` Ghost) |
| `scar_qw4_align_4k_dma_slot_stride` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Alinhador overflow-safe a `4 KiB` + folga de `4 KiB` para DMA direto `F_NOCACHE` (`>= 64 KiB`) |
| `scar_qw4_init_gpu_scache_params` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Inicializador único de `ScarGpuQw4ScacheParams` compartilhado por Metal (`chunk` + `step`) e CUDA (`has_tag`, `write_tag` mascarado por `SUPERSEDE`) |
| `ScarQw4SlabAliasPlan` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Plano determinístico de aliasing temporal dos 2 slabs ping-pong de prefill na cauda dos pools `S3-FIFO` |
| `scar_qw4_plan_slab_alias` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Planejador C99 puro (overflow-safe, sem cruzamento de `MTLBuffer`, pulando caudas parciais) de aliasing `LayerMoESlab <-> S3-FIFO` |
| `scar_qw4_validate_hc_layer_geom` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Validador único fail-closed de geometria HC4 8-tensores e `hc_count` uniforme (C99, Metal, CUDA) |
| `scar_qw4_validate_dn_layer_geom` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Validador único fail-closed de presença 9-tensores DeltaNet, exclusão mútua QSA e geometria (C99, Metal, CUDA) |
| `scar_qw4_validate_moe_layer_geom` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Validador único fail-closed de consistência cruzada MoE gate/slab/shared (C99, Metal, CUDA) |
| `SCAR_QW4_METAL_OVERRIDE_ENV_COUNT` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Constante `6` da tabela única de env vars `SCAR_METAL_*` isoladas por `ScarQw4SelfTestEnvGuard` e `ScopedLruEnv` |
| `scar_qw4_metal_override_env_name` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++ | Resolvedor único dos 6 nomes de env vars `SCAR_METAL_*` compartilhado por CLI `--self-test` e `test_metal_phase1.mm` |
| `SCAR_QW4_DESC_NONE` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Sentinela `UINT32_MAX` de descritor ausente em `ScarQw4ParsedTopology` |
| `SCAR_QW4_RSLOT_COUNT` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Contagem canônica `6` de slots raiz de `ScarQw4ParsedTopology` |
| `SCAR_QW4_LSLOT_COUNT` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Contagem canônica `34` de slots por camada de `ScarQw4LayerTopology` |
| `ScarQw4LayerTopology` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Geometria validada + tabela densa `desc_idx[34]` por camada `SCARQW41` (C99, Metal, CUDA) |
| `ScarQw4ParsedTopology` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Topologia metadata-only unificada `SCARQW41` (0 page faults em payloads; C99, Metal, CUDA) |
| `scar_qw4_parse_topology` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Parser/validador único metadata-only de descritores e topologia `SCARQW41` compartilhado por `open()` de CPU, Metal e CUDA |
| `scar_qw4_parsed_topology_free` | `native/include/ai/poc/scar_qw4_internal.h` | C/C++/CUDA | Liberador idempotente `NULL`-safe de `ScarQw4ParsedTopology` (C99, Metal, CUDA) |

### Estado 2 — Uso Único em Header/Shader Compartilhado (`<= 1` consumidor ativo)

| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `SCAR_QW4_RMS_AUX0_HAS_W_BIT` | `native/include/ai/poc/scar_qw4_math.inc` | Bit `0x01u` `has_w` em `ep.aux0` |
| `SCAR_QW4_RMS_AUX0_SKIP_RMS_BIT` | `native/include/ai/poc/scar_qw4_math.inc` | Bit `0x02u` `skip_rms` em `ep.aux0` |
| `SCAR_QW4_RMS_AUX0_Z_GATE_BIT` | `native/include/ai/poc/scar_qw4_math.inc` | Bit `0x04u` `apply_z_gate` em `ep.aux0` |
| `SCAR_QW4_RMS_AUX0_STRIDE_SHIFT` | `native/include/ai/poc/scar_qw4_math.inc` | Shift `3u` de `row_stride` em `ep.aux0` |
| `scar_qw4_scache_swap_slot_host` | `native/include/ai/poc/scar_qw4_internal.h` | Swap in-place FP32/FP16 + aux de dois slots `ScarRingBank`, `1×` em `scar_qw4_scache_reverse_range_host` |
| `scar_qw4_state_v2_flags_from_cfg` | `native/include/ai/poc/scar_qw4_internal.h` | Derivador `1×` em `scar_qw4_state_bind_init_common` |

### Estado 3 — Dívida DRY Aberta

- **0 itens.**
