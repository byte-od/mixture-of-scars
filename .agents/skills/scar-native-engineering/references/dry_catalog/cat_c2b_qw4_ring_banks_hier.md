# Categoria C2b — `ScarRingBank`, Metadados `d_sc_meta`, `MasterCtrlRing` Cauchy–Schwarz & Poda

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `C2b`** · **`87` Estado 1 + `7` Estado 2 = `94` símbolos (`0` Estado 3)**

## Categoria C2b — `ScarRingBank`, Metadados `d_sc_meta`, `MasterCtrlRing` Cauchy–Schwarz & Poda

### Estado 1 — Canônico Compartilhado (Reuso Obrigatório, Zero Bypass)
| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `SCAR_QW4_SC_META_HDR_LEN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Cabeçalho fixo `8u` `uint32` do buffer GPU `d_sc_meta` (`scar_math_2e_core.inc` + `scar_infer_shaders.metal`) |
| `SCAR_QW4_SC_META_PER_KV` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Stride `4u` `uint32` por cabeça KV em `d_sc_meta` (`scar_math_2e_core.inc` + `scar_infer_shaders.metal`) |
| `SCAR_QW4_SC_META_INNOV_IDX` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice `3u` de `scache_innovation` em `d_sc_meta` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `scar_core_qw4_sc_meta_len` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Tamanho `8 + 4 * n_kv` do buffer `d_sc_meta` (`scar_qw4_metal.mm` + testes) |
| `SCAR_QW4_SC_META_BIORTH_EVICT_IDX` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice de cabeçalho `5u` de `d_sc_meta` sinalizando `evict_flag` entre 6a e 6b |
| `SCAR_QW4_SC_META_KV_BCNT_OFF` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset `0u` de `bcnt` no bloco por cabeça KV de `d_sc_meta` (`scar_qw4_containers.c` + `scar_infer_shaders.metal`) |
| `SCAR_QW4_SC_META_KV_SEMA_OFF` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset `1u` de `surp_ema` (bits f32) no bloco por cabeça KV de `d_sc_meta` |
| `SCAR_QW4_SC_META_KV_GINV_VALID_OFF` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset `2u` da flag de validade de `G_inv` (`0` = reconstruir via Cholesky, `1` = Woodbury pronto) |
| `SCAR_QW4_SC_META_KV_GINV_WRITES_OFF` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset `3u` do contador de escritas Woodbury de `G_inv` |
| `scar_core_qw4_ring_age_u32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Idade circular exata de slot no `SlidingRing` (`C99` + `MSL` + `CUDA`, Step 2B) |
| `SCAR_QW4_MAX_RING_BANKS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto canônico `8u` de bancos `ScarRingBank` disjuntos (`scar_qw4_engine.h` + `scar_qw4_containers.c` + `MSL` + `CUDA`, Wave 2D-0) |
| `SCAR_QW4_BANK_EPHEMERAL` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Flag `0x01u` de banco efêmero (`0 B` em `SCARQW4S v2`, proíbe `PROMOTE`, Wave 2D-0) |
| `SCAR_QW4_BANK_PROMOTE` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Flag `0x02u` habilitando promoção de evicção do banco para `W_fast`/`Biorth`/`.uscar` (`C99` + `MSL` + `CUDA`, Wave 2D-0) |
| `SCAR_QW4_BANK_ACTIVE_MASK` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Máscara `EPHEMERAL \| PROMOTE \| ELASTIC \| SUPERSEDE \| FREEZE_ONCE` de políticas ativas fail-closed (Wave 2D-3) |
| `SCAR_QW4_BANK_ELASTIC` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Flag `0x04u` de evicção elástica 2-Zonas em Bank 0 (`C99` + `MSL` + `CUDA` + `scar_qw4_containers.c` + Gate 34, Wave 2D-3) |
| `SCAR_QW4_ELASTIC_MIN_CAP` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Capacidade mínima `16u` de Bank 0 para modo elástico 2-Zonas (`scar_qw4_engine.h` + `scar_qw4_containers.c` + Gate 34, Wave 2D-3) |
| `SCAR_QW4_SC_CTRL_RING_ELASTIC` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Bit `0x04u` de `bank_ctrl_flags` sinalizando 2-Zonas elástico Bank 0 (`scar_math_2e_core.inc`, Wave 2D-3) |
| `scar_core_qw4_bank_ctrl_elastic` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Extrator `ring_elastic` de `bank_ctrl_flags` (`MSL` + `CUDA`, Wave 2D-3) |
| `scar_core_qw4_ring_aux_has_birth` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Predicado único `(nb >= 2 \|\| is_elastic)` de alocação/leitura de `ring_birth` (`C99` + `Metal` + `MSL` + `CUDA`, Wave 2D-3) |
| `scar_core_qw4_elastic_tail_len` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Cauda FIFO protegida exata `(cap >= 16) ? (cap >> 2) : 0u` do modo elástico 2-Zonas (`C99` + `MSL` + `CUDA` + Gate 34, Wave 2D-3) |
| `SCAR_QW4_REACTIVE_MAX_PERIOD` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Período máximo `16u` de detecção de ciclo reativo (`scar_qw4_engine.h` + `C99` + `MSL` + `CUDA`, Wave 2D-3) |
| `SCAR_QW4_REACTIVE_DEFAULT_PEN_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Penalidade padrão `0.35f` do anti-loop reativo quando `anti_loop_pen == 0` (`scar_qw4_engine.h` + Gate 34, Wave 2D-3) |
| `scar_core_qw4_top8_margin_term_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Termo overflow-safe `0.5*(z0 - zk)/k_cap` da margem `m_8` (`MSL` + Gate 34, Wave 2D-3) |
| `scar_core_qw4_top8_margin_finish_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Finalizador `2.0 * half_acc` da margem `m_8` (`MSL` + Gate 34, Wave 2D-3) |
| `scar_core_qw4_adaptive_inv_temp_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Multiplicador Zero-Sync `1 + gain / (1 + 6 * m_8)` de auto-temperatura (`C99` + `MSL` + `CUDA` + Gate 34, Wave 2D-3) |
| `scar_core_qw4_samp_cycle_rpos` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Extrator `rpos` de `ScarGpuQw4SampleParams.cycle_meta` (`MSL` + `CUDA`, Wave 2D-3) |
| `scar_core_qw4_samp_cycle_period` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Extrator `cyc_period` de `ScarGpuQw4SampleParams.cycle_meta` (`MSL` + `CUDA`, Wave 2D-3) |
| `scar_core_qw4_recent_chron_idx` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice cronológico `0..rlen-1` no anel circular `recent_tokens` (`scar_qw4_engine.h` + `C99` + `MSL` + `CUDA`, Wave 2D-3) |
| `SCAR_QW4_BANK_SUPERSEDE` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Flag `0x08u` de `ArtifactRing` com compactação cronológica sem buracos por `ring_tag` (`C99` + `MSL` + `CUDA` + `scar_qw4_containers.c`, Wave 2D-2) |
| `SCAR_QW4_BANK_FREEZE_ONCE` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Flag `0x10u` de `GoalPin` write-once com transbordo transparente para Bank 0 (`C99` + `MSL` + `CUDA` + `scar_qw4_containers.c`, Wave 2D-2) |
| `SCAR_QW4_ROUTE_BANK_MASK` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Máscara `0x07u` de banco em `route_ids[]` (`scar_qw4_engine.h` + `scar_qw4_containers.c` + `scar_qw4_agent.c`, Wave 2D-2) |
| `SCAR_QW4_ROUTE_SUPERSEDE_BEFORE` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Bit `0x40u` de fronteira supersede-before-write em `route_ids[]` (`scar_qw4_engine.h` + `scar_qw4_containers.c` + `scar_qw4_agent.c`, Wave 2D-2) |
| `SCAR_QW4_ROUTE_CLEAR_BEFORE` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Bit `0x80u` de fronteira clear-before-write (`DiagRing`) em `route_ids[]` (`scar_qw4_engine.h` + `scar_qw4_containers.c` + `scar_qw4_agent.c`, Wave 2D-2) |
| `SCAR_QW4_SC_CTRL_RING_FP16` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Bit `0x01u` de `bank_ctrl_flags` habilitando `Ring K/V FP16` (`scar_math_2e_core.inc`, Wave 2D-2) |
| `SCAR_QW4_SC_CTRL_HAS_RING_TAG` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Bit `0x02u` de `bank_ctrl_flags` sinalizando `ring_tag` em `ring_aux` (`scar_math_2e_core.inc`, Wave 2D-2) |
| `SCAR_QW4_SC_CTRL_CLEAR_SHIFT` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Shift `8u` da máscara `clear_mask` em `bank_ctrl_flags` (`scar_math_2e_core.inc`, Wave 2D-2) |
| `scar_core_qw4_pack_bank_ctrl` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Empacotador `(ring_fp16, has_tag, ring_elastic, clear_mask)` -> `ScarGpuQw4ScacheParams.bank_ctrl_flags` (`Metal` + `CUDA`, Wave 2D-2/2D-3) |
| `scar_core_qw4_bank_ctrl_ring_fp16` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Extrator `ring_fp16` de `bank_ctrl_flags` (`MSL` + `CUDA`, Wave 2D-2) |
| `scar_core_qw4_bank_ctrl_has_tag` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Extrator `has_tag` de `bank_ctrl_flags` (`MSL` + `CUDA`, Wave 2D-2) |
| `scar_core_qw4_ring_aux_birth_off` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset único de `ring_birth` dentro de `ring_aux` (`Metal` + `MSL` + `CUDA`, Wave 2D-2) |
| `scar_core_qw4_ring_aux_tag_off` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset único de `ring_tag` dentro de `ring_aux` (`Metal` + `MSL` + `CUDA`, Wave 2D-2) |
| `scar_core_qw4_ring_aux_kvexp_off` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset único de `ring_kv_exp` dentro de `ring_aux` (`Metal` + `MSL` + `CUDA`, Wave 2D-2) |
| `scar_core_qw4_ring_aux_rows` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Total de linhas `uint32[ring_len]` co-locadas em `ring_aux` (`scar_qw4_internal.h` + `CUDA`, Wave 2D-2) |
| `SCAR_QW4_DEFAULT_CLI_RING_LEN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Padrão CLI `512u` preservando `K=1` `0.0-ULP` com `MAX=2048u` (`scar_qw4_tool_common.h` + Gate 29, Wave 2D-0) |
| `SCAR_QW4_SC_META_EVICT_STEP_IDX` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice `6u` de `d_sc_meta` repassando `evict_step = ring_birth[gslot]` de `6a` para `6b` (`MSL` + `CUDA`, Wave 2D-0) |
| `SCAR_QW4_SC_META_EVICT_BANK_IDX` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice `7u` de `d_sc_meta` registrando o banco evictado (`MSL` + `CUDA`, Wave 2D-0) |
| `SCAR_QW4_SC_META_BANK_WORDS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Stride `4u` `uint32` por `ScarRingBank` em `d_sc_meta` e `sc_bank_state` (`C99` + `Metal` + `CUDA`, Wave 2D-0) |
| `SCAR_QW4_SC_META_BANK_RPOS_OFF` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset `0u` de `rpos` por banco em `d_sc_meta`/`sc_bank_state` (`C99` + `MSL` + `CUDA`, Wave 2D-0) |
| `SCAR_QW4_SC_META_BANK_RVAL_OFF` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset `1u` de `rval` por banco em `d_sc_meta`/`sc_bank_state` (`C99` + `MSL` + `CUDA`, Wave 2D-0) |
| `SCAR_QW4_SC_META_BANK_WC_OFF` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset `2u` de `write_count` por banco em `d_sc_meta`/`sc_bank_state` (`C99` + `MSL` + `CUDA`, Wave 2D-0) |
| `SCAR_QW4_SC_META_BANK_FLAGS_OFF` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset `3u` de flags/pad por banco em `d_sc_meta`/`sc_bank_state` (`C99` + `MSL` + `CUDA`, Wave 2D-0) |
| `SCAR_QW4_SC_META_BSPEC_OFFSET_OFF` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset `0u` de `offset` no espelho `bank_spec` de `d_sc_meta` (`C99` + `Metal` + `CUDA`, Wave 2D-0) |
| `SCAR_QW4_SC_META_BSPEC_CAP_OFF` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset `1u` de `cap` no espelho `bank_spec` de `d_sc_meta` (`C99` + `Metal` + `CUDA`, Wave 2D-0) |
| `SCAR_QW4_SC_META_BSPEC_POL_OFF` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset `2u` de `policy_flags` no espelho `bank_spec` de `d_sc_meta` (`C99` + `Metal` + `CUDA`, Wave 2D-0) |
| `scar_core_qw4_sc_meta_kv_off` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset unificado `(hkv, bkt, num_buckets)` em `d_sc_meta` (`scar_qw4_containers.c` + `MSL` + `CUDA`, Wave 2D-0) |
| `scar_core_qw4_sc_meta_bank_state_off` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset unificado `bank_state[b]` em `d_sc_meta` (`scar_qw4_containers.c` + `MSL` + `CUDA`, Wave 2D-0) |
| `scar_core_qw4_sc_meta_bank_spec_off` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset unificado `bank_spec[b]` em `d_sc_meta` (`scar_qw4_containers.c` + `Metal` + `CUDA`, Wave 2D-0) |
| `scar_core_qw4_sc_meta_len_ex` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Tamanho estendido `d_sc_meta` suportando `K` bancos e `K_b` baldes Biorth (`scar_qw4_internal.h` + `scar_qw4_containers.c`, Wave 2D-0) |
| `scar_core_qw4_pack_bank_cfg` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Empacotador bit-a-bit `(num_banks, write_bank, read_mask, biorth_buckets)` em `ScarGpuQw4ScacheParams.bank_cfg` (`Metal` + `CUDA` + Gate 31, Wave 2D-0) |
| `scar_core_qw4_bank_cfg_num_banks` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Extrator de `num_banks >= 1` de `bank_cfg` (`MSL` + `CUDA` + Gate 31, Wave 2D-0) |
| `scar_core_qw4_bank_cfg_write_bank` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Extrator de `write_bank` de `bank_cfg` (`MSL` + `CUDA` + Gate 31, Wave 2D-0) |
| `scar_core_qw4_bank_cfg_read_mask` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Extrator de `read_mask` (`0 -> 0xFF`) de `bank_cfg` (`MSL` + `CUDA` + Gate 31, Wave 2D-0) |
| `scar_core_qw4_bank_cfg_biorth_buckets` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Extrator de `biorth_buckets >= 1` de `bank_cfg` (`MSL` + `CUDA` + Gate 31, Wave 2D-0) |
| `scar_core_qw4_ring_birth_age_u32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Idade global exata via `ring_birth[gslot]` para bancos não-consecutivos (`C99` + `MSL` + `CUDA` + Gate 31, Wave 2D-0) |
| `ScarQw4RingBankSpec` | `native/include/scar_gpu_abi_structs.inc` | C11 / C++20 / CUDA / MSL | Descritor ABI 16B de `ScarRingBank` (`offset, cap, policy_flags, pad0`) compartilhado em todos os backends e `SCARQW4S v2` (Wave 2D-0) |
| `SCAR_QW4_HIER_BLOCK_SHIFT` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Shift `5u` (`32` slots/bloco) da hierarquia `MasterCtrlRing` (`C99` + `MSL` + `CUDA` + `scar_qw4_internal.h`, Wave 2D-4) |
| `SCAR_QW4_HIER_BLOCK_SIZE` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Tamanho fixo `32u` slots por bloco selado `MasterCtrlRing` (`C99` + `Metal` + `MSL` + `CUDA`, Wave 2D-4) |
| `SCAR_QW4_HIER_BLOCK_MASK` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Máscara `31u` de fronteira de selagem de bloco `MasterCtrlRing` (`C99` + `MSL` + `CUDA`, Wave 2D-4) |
| `SCAR_QW4_HIER_MAX_BLOCKS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `64u` blocos selados (`2048/32`) para `s_blk_elig`/`s_blk_pruned` (`C99` + `MSL` + `CUDA`, Wave 2D-4) |
| `SCAR_QW4_HIER_BALL_META_FLOATS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Cabeçalho 16B (`4u` floats: `r_rot, r_nope, valid_f32, c_norm`) alinhando `c_B` a `float4` (`C99` + `MSL` + `CUDA`, Wave 2D-4) |
| `SCAR_QW4_HIER_BALL_R_ROT_OFF` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset `0u` de `r_rot` no cabeçalho de bola `MasterCtrlRing` (`scar_qw4_internal.h` + `C99` + `MSL` + `CUDA`, Wave 2D-4) |
| `SCAR_QW4_HIER_BALL_R_NOPE_OFF` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset `1u` de `r_nope` no cabeçalho de bola `MasterCtrlRing` (`scar_qw4_internal.h` + `C99` + `MSL` + `CUDA`, Wave 2D-4) |
| `SCAR_QW4_HIER_BALL_VALID_OFF` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset `2u` de `valid_f32` (`0.0f`/`1.0f`) no cabeçalho de bola (`scar_qw4_internal.h` + `C99` + `MSL` + `CUDA`, Wave 2D-4) |
| `SCAR_QW4_HIER_BALL_CNORM_OFF` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset `3u` de `c_norm` no cabeçalho de bola (`scar_qw4_internal.h` + `C99` + `MSL` + `CUDA`, Wave 2D-4) |
| `SCAR_QW4_HIER_INV_BLOCK_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Fator exato `2^-5 = 0.03125f` de pré-escala do centroide de 32 slots (`scar_qw4_internal.h` + `MSL` + `CUDA`, Wave 2D-4) |
| `SCAR_QW4_HIER_FP16_EXP_LIMIT` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limite `100` de `k_exp` FTZ-imune em selagem `ring_fp16` (`scar_qw4_internal.h` + `MSL` + `CUDA`, Wave 2D-4) |
| `SCAR_QW4_HIER_MIN_NORM_BITS_U32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso normal `2^-100` (`0x0D800000u`) AGX-FTZ-imune para selagem FP32 (`scar_qw4_internal.h` + `MSL` + `CUDA`, Wave 2D-4) |
| `SCAR_QW4_HIT_BUF_WORDS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Tamanho `8u` words (`32B`) do buffer `d_uscar_hits` (`Metal` + `CUDA` + `test_metal_phase1.mm`, Wave 2D-4) |
| `SCAR_QW4_HIT_BUF_STRIDE` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Stride `4u` words (`16B`) entre passo final e acumulador prefill em `d_uscar_hits` (`Metal` + `CUDA`, Wave 2D-4) |
| `SCAR_QW4_HIT_BUF_USCAR_OFF` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset `0u` de hits `.uscar v2` em `d_uscar_hits` (`Metal` + `CUDA`, Wave 2D-4) |
| `SCAR_QW4_HIT_BUF_PRUNED_OFF` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset `1u` de blocos podados `hier_pruned_blocks` em `d_uscar_hits` (`MSL` + `Metal` + `CUDA`, Wave 2D-4) |
| `SCAR_CS_BALL_EPS_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Margem relativa `1e-4f` de cota Cauchy-Schwarz e poda `Tsallis-1.5` (`scar_math_2e_core.inc`, Wave 2D-4) |
| `SCAR_CS_SAT_CEIL_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto finito anti-saturação `1.0e37f` em selagem e cota Cauchy-Schwarz (`scar_math_2e_core.inc` + `C99` + `MSL` + `CUDA` + `ScarPhysicalSCacheO1`, Wave 2D-4) |
| `scar_core_qw4_hier_num_blocks` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Contagem de blocos seláveis `ring_len >> 5` (`scar_qw4_internal.h` + `C99` + `Metal` + `MSL` + `CUDA`, Wave 2D-4) |
| `scar_core_qw4_hier_ball_stride` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Stride `hd + 4u` floats por bola `MasterCtrlRing` (`scar_qw4_internal.h` + `C99` + `MSL` + `CUDA`, Wave 2D-4) |
| `scar_core_cs_ball_upper_bound_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Cota superior fail-closed Cauchy-Schwarz com guarda `c_norm` anti-cancelamento (`Qw4 C99/MSL/CUDA` + `ScarPhysicalSCacheO1` + Gate 35, Wave 2D-4) |
| `scar_core_tsallis15_can_prune_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Predicado exato fail-closed de poda `Tsallis-1.5` `0.0-ULP` (`Qw4 C99/MSL/CUDA` + `ScarPhysicalSCacheO1` + Gate 35, Wave 2D-4) |

### Estado 2 — Uso Único (`<= 1` uso direto ou `1` TU local, Alvo de Promoção Definido)
| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `SCAR_QW4_BANK_KNOWN_MASK` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (máscara completa `0x1Fu` de políticas `ScarRingBank`) |
| `SCAR_QW4_REACTIVE_MAX_PEN_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (teto `8.0f` de penalidade reativa, `1×` em `scar_qw4_reactive_pen_f32`, Wave 2D-3) |
| `SCAR_QW4_SC_META_BSPEC_PAD_OFF` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (offset `3u` de `pad0` no espelho `bank_spec` de `d_sc_meta`) |
| `SCAR_QW4_ROUTE_KNOWN_MASK` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (máscara `0xC7u` de bits válidos em `route_ids[]`, `1×` em `scar_qw4_validate_route_step`, Wave 2D-2) |
| `scar_core_qw4_bank_ctrl_clear_mask` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (extrator `clear_mask` de `bank_ctrl_flags`, `1×` em `k_qw4_scache_bank_clear` CUDA, Wave 2D-2) |
| `scar_core_qw4_pack_samp_cycle_meta` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (empacotador `(rpos, cyc_period)` em `ScarGpuQw4SampleParams.cycle_meta`, `1×` em `scar_qw4_init_gpu_sample_params`, Wave 2D-3) |
| `SCAR_CS_PRUNE_MARGIN_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (margem absoluta `1e-3f` em `scar_core_tsallis15_can_prune_f32`, Wave 2D-4) |

### Estado 3 — Dívida DRY Aberta
- **0 itens.**
