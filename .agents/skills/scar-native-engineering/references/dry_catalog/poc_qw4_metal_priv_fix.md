# Catálogo DRY — PoC Qwen4 (Paper 2b) — `scar_qw4_metal_priv.h` & `scar_qw4_test_fixture.h`

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `POC5`** · **`67` Estado 1 + `10` Estado 2 = `77` símbolos (`0` Estado 3)**

### Estado 1 — Canônico Compartilhado (`>= 2` usos ativos)

| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `qw4_metal_lru_parse_open_env` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Parser estrito fail-closed de env/orçamento MoE LRU compartilhado por `scar_qw4_metal_lru_v1.mm` e `scar_qw4_metal_lru_stub.mm` |
| `ScarQw4MetalEngine` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Estado interno completo do motor Metal Qwen4 compartilhado entre `scar_qw4_metal.mm` e `lru_{v1,stub}.mm` |
| `Qw4MtlLayer` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Descritor de camada Metal (DeltaNet/SCache/MoE/HC4/PLE) compartilhado entre Full-ZC e LRU v1 |
| `Qw4MoeLruExpertMeta` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Metadados de offsets/comprimentos por especialista MoE compartilhados entre `scar_qw4_metal.mm` e `v1/scar_qw4_metal_lru_v1.mm` |
| `Qw4MtlLruOpenPolicy` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Política mínima de abertura MoE LRU/Slab-Stream compartilhada entre `scar_qw4_metal.mm` e `lru_{v1,stub}.mm` |
| `Qw4PrefillCbState` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Estado ARC-safe de command buffers compartilhado entre prefill Full-ZC e `lru_v1.mm` |
| `Qw4RoutedSlotCaps` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Acumulador de limites de tiles/scar/blk64/SGM de especialistas MoE compartilhado entre Full-ZC e `lru_v1.mm` |
| `qw4_drain_cb` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Drenagem ARC-safe fail-closed de `MTLCommandBuffer` compartilhada por `scar_qw4_metal.mm` e `lru_v1.mm` |
| `qw4_merge_routed_slot_caps` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Fusão de capacidades de slots MoE roteados (`tiles`, `scar_rank`, `blk64`, `i4_sgm`) |
| `qw4_validate_and_build_routed_slot` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Wrapper Metal sobre `scar_qw4_validate_and_build_routed_slot` (Full-ZC + `lru_v1.mm`) |
| `qw4_can_use_i4_sgm_moe_batch` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Predicado de elegibilidade `simdgroup_matrix` para lotes MoE agrupados (Full-ZC + `lru_v1.mm`) |
| `qw4_select_i4_sgm_pso` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Seletor único de PSO SGM (`pso_block_gemm_i4_sgm_base` quando `r==0 && sp==0`, caso contrário `pso_block_gemm_i4_sgm`) compartilhado por GEMM denso e MoE `gate_up`/`down` |
| `qw4_layer_apply_routed_caps` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Aplicação de `Qw4RoutedSlotCaps` em `Qw4MtlLayer` (Full-ZC + `lru_v1.mm`) |
| `qw4_layer_read_routed_caps` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Leitor único de `Qw4RoutedSlotCaps` a partir de `Qw4MtlLayer` (Full-ZC + `lru_v1.mm`) |
| `SCAR_QW4_FAST_GEMV_I4` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Bitmask `0x01u` de especialização zero-SRAM `B=1` `INT4_BLK64` puro (`r==0 && sp==0`) |
| `SCAR_QW4_FAST_GEMV_E8H` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Bitmask `0x02u` de especialização zero-SRAM `B=1` `E8H_12B`/`E8H_14B_PURE` |
| `SCAR_QW4_FAST_GEMV_JRACE4` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Bitmask `0x04u` de especialização `B=1` `JOINT_RACE4_E8` (`2 KiB` TG-SRAM `char4 e8_2x`) |
| `SCAR_QW4_FAST_GEMV_I4_SCAR` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Bitmask `0x08u` de especialização zero-SRAM `B=1` `INT4_BLK64 + INT4_SCAR/COL_SPIKE` |
| `SCAR_QW4_FAST_GEMV_FALLBACK` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Bitmask `0x80u` de fallback universal `k_qw4_block_gemv` (`FP32` scales, `2-bit` scar ou codecs legados) |
| `qw4_gp_fast_gemv_mask` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Classificador único de bitmask fast-PSO `B=1` por `ScarGpuBlockGemvParams` (standalone + MoE caps) |
| `qw4_fast_gemv_mask_eligible` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Predicado único de elegibilidade fast-PSO `<=2` passes sem `FALLBACK` (`scar_qw4_metal.mm` + `scar_qw4_metal_lru_v1.mm`) |
| `qw4_cap_moe_win_for_x_col` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Limite de janela MoE sob reutilização de `d_x_col` em modelos com cicatriz/spike (Full-ZC + `lru_v1.mm`) |
| `qw4_next_moe_indirect_win` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Alinhamento de janelas MoE indiretas evitando caudas sub-SGM (Full-ZC + `lru_v1.mm`) |
| `qw4_encode_rms_2e` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Codificador cross-TU `SCAR_MTL_INTERNAL` de norma RMS `2^E` (`scar_qw4_metal.mm` -> `lru_v1.mm`) |
| `qw4_encode_hc_mix_input` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Codificador cross-TU `SCAR_MTL_INTERNAL` de mistura HC4 de entrada (`scar_qw4_metal.mm` -> `lru_v1.mm`) |
| `qw4_encode_moe_route` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Codificador cross-TU `SCAR_MTL_INTERNAL` de roteamento MoE Top-K `Tsallis-1.5` (`scar_qw4_metal.mm` -> `lru_v1.mm`) |
| `qw4_encode_moe_shared_gate` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Codificador cross-TU `SCAR_MTL_INTERNAL` de porta do `shared_expert` (`scar_qw4_metal.mm` -> `lru_v1.mm`) |
| `qw4_encode_moe_shared_body` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Codificador cross-TU `SCAR_MTL_INTERNAL` de corpo do `shared_expert` (`scar_qw4_metal.mm` -> `lru_v1.mm`) |
| `qw4_encode_moe_decode_wave` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Codificador cross-TU `SCAR_MTL_INTERNAL` de onda MoE `B=1` (`scar_qw4_metal.mm` -> `lru_v1.mm`) |
| `qw4_encode_moe_grouped_gemm` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Codificador cross-TU `SCAR_MTL_INTERNAL` de GEMM MoE agrupado (`scar_qw4_metal.mm` -> `lru_v1.mm`) |
| `qw4_encode_moe_accum` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Codificador cross-TU `SCAR_MTL_INTERNAL` de acumulação MoE Top-K + shared (`scar_qw4_metal.mm` -> `lru_v1.mm`) |
| `qw4_encode_res_add` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Codificador cross-TU `SCAR_MTL_INTERNAL` de soma residual HC (`scar_qw4_metal.mm` -> `lru_v1.mm`) |
| `qw4_encode_final_readout` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Codificador cross-TU `SCAR_MTL_INTERNAL` de readout final `Tsallis-1.5` + `Noble-8 QMC` (`scar_qw4_metal.mm` -> `lru_v1.mm`) |
| `qw4_metal_encode_layer_attn_batch` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Codificador cross-TU `SCAR_MTL_INTERNAL` de bloco DeltaNet/SCache em lote (`scar_qw4_metal.mm` -> `lru_v1.mm`) |
| `qw4_metal_encode_layer_moe_indirect_window` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Codificador cross-TU `SCAR_MTL_INTERNAL` de janela MoE indireta (`scar_qw4_metal.mm` -> `lru_v1.mm`) |
| `qw4_metal_lru_resolve_open_policy` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Hook de borda `v1/stub` de resolução de política LRU/Full-ZC na abertura |
| `qw4_metal_lru_open_pre_scratch` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Hook de borda `v1/stub` de pré-dimensionamento LRU/Slab-Stream pré-scratch |
| `qw4_metal_lru_can_fit_moe_tier` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Hook de borda `v1/stub` de folga RWSS para tiers de super-batch MoE |
| `qw4_metal_lru_release_slab_stream` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Hook de borda `v1/stub` de liberação de `Slab-Stream` |
| `qw4_metal_lru_open_alloc_pools` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Hook de borda `v1/stub` de alocação dos pools GPU `S3-FIFO` |
| `qw4_metal_lru_close` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Hook de borda `v1/stub` de encerramento ARC/GCD seguro do subsistema LRU |
| `qw4_metal_lru_reset_pins` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Hook de borda `v1/stub` de limpeza de camada pinada no `reset_state` |
| `qw4_metal_lru_fill_stats` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Hook de borda `v1/stub` de preenchimento de `ScarQw4MetalLruStats` |
| `qw4_metal_lru_decode_layer` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Hook de borda `v1/stub` de decode `B=1` via Wave-LRU S3-FIFO |
| `qw4_metal_lru_sync_event_on_fail` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Hook de borda `v1/stub` de sincronização de `MTLSharedEvent` e despinagem em erro |
| `qw4_metal_lru_encode_layer_batch` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Hook de borda `v1/stub` de camada MoE em lote via LRU |
| `qw4_metal_lru_prefill_super_chunk_layers` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | ObjC++ | Hook de borda `v1/stub` de prefill super-chunk sobre Slab-Stream/LRU |
| `scar_test_qw4_reseal_state_crcs` | `native/tests/poc/scar_qw4_test_fixture.h` | C/C++ | Helper único de resselagem dual CRC32 `SCARQW4S` para suítes adversariais C99/Metal |
| `scar_test_qw4_fill_harmonic` | `native/tests/poc/scar_qw4_test_fixture.h` | C/C++ | Gerador harmônico determinístico Zero-Gaussiana de fixtures Qwen4-SCache |
| `scar_test_qw4_encode_mat` | `native/tests/poc/scar_qw4_test_fixture.h` | C/C++ | Codificador de matriz `SC2DSCAR v2` estendido de teste |
| `scar_test_qw4_build_full_fixture` | `native/tests/poc/scar_qw4_test_fixture.h` | C/C++ | Construtor de bundle sintético completo Qwen4-SCache (DeltaNet+SCache+MoE+HC4+PLE+BPE+`.uscar v2`) |
| `scar_test_qw4_build_full_fixture_ex` | `native/tests/poc/scar_qw4_test_fixture.h` | C/C++ | Construtor parametrizado (`FINAL_NORM` ou `FINAL_HC` raiz `lowrank=5*D` sem `FINAL_NORM`) |
| `SCAR_TEST_QW4_FIX_FINAL_HC` | `native/tests/poc/scar_qw4_test_fixture.h` | C/C++ | Bitmask flag `1` de fixture Qwen4-SCache: emite `FINAL_HC` raiz (`lowrank=5*D`) sem `FINAL_NORM` |
| `SCAR_TEST_QW4_FIX_RAW_F16_T2` | `native/tests/poc/scar_qw4_test_fixture.h` | C/C++ | Bitmask flag `2` de fixture Qwen4-SCache: promove projeções da allowlist Tier-2 para `RAW_FP16` |
| `SCAR_TEST_QW4_FIX_BAD_RAW_F16_QKV` | `native/tests/poc/scar_qw4_test_fixture.h` | C/C++ | Bitmask flag `4` adversarial: força `RAW_FP16` em `DN_IN_QKV` fora da allowlist (deve ser rejeitado fail-closed) |
| `SCAR_TEST_QW4_FIX_BAD_NAN_F16` | `native/tests/poc/scar_qw4_test_fixture.h` | C/C++ | Bitmask flag `8` adversarial: injeta `0x7E00` (`qNaN`) em `DN_IN_A` `RAW_FP16` (deve ser rejeitado fail-closed) |
| `SCAR_TEST_QW4_FIX_APEX_HEADS_F16` | `native/tests/poc/scar_qw4_test_fixture.h` | C/C++ | Bitmask flag `64`: emite `EMBED_TOKENS` e `LM_HEAD` separados em `RAW_FP16` |
| `SCAR_TEST_QW4_FIX_APEX_TIED_HEAD` | `native/tests/poc/scar_qw4_test_fixture.h` | C/C++ | Bitmask flag `128`: emite `EMBED_TOKENS` amarrado em `RAW_FP16` sem `LM_HEAD` separado |
| `SCAR_TEST_QW4_FIX_TWISTED_E8_MOE` | `native/tests/poc/scar_qw4_test_fixture.h` | C/C++ | Bitmask flag `256`: codifica projeções densas e experts MoE em `Twisted-E8` (`Triple`/`JointRace4` em `V1=0`; +`Dual`/`Race4` em `V1=1`) |
| `SCAR_TEST_QW4_FIX_BAD_NAN_EMBED` | `native/tests/poc/scar_qw4_test_fixture.h` | C/C++ | Bitmask flag `512` adversarial: injeta `0x7E00` (`qNaN`) em `EMBED_TOKENS` `RAW_FP16` (rejeição fail-closed) |
| `SCAR_TEST_QW4_FIX_HC_INT4` | `native/tests/poc/scar_qw4_test_fixture.h` | C/C++ | Bitmask flag `1024`: codifica as 6 matrizes HC `{DOWN,UP}` (`FINAL_HC` + `ATTN`/`MLP`) como `INT4_BLK64` `SC2D_BLOB` |
| `SCAR_TEST_QW4_FIX_WAVE_U2B_CODECS` | `native/tests/poc/scar_qw4_test_fixture.h` | C/C++ | Bitmask flag `2048`: codifica `embed`/`dense`/`MoE` nos modos Wave U2B (`JOINT_RACE4_E8`, `E8H_12B`; +`HOLO4_E8H_14B` em `V1=1`) |
| `scar_test_qw4_build_full_fixture_custom` | `native/tests/poc/scar_qw4_test_fixture.h` | C/C++ | Construtor parametrizado (`SCAR_TEST_QW4_FIX_*` bitmask, `moe_inter`, `top_k`, `include_moe`) de fixtures Qwen4 |
| `SCAR_TEST_QW4_FIX_SPLIT_MOE_BLOB` | `native/tests/poc/scar_qw4_test_fixture.h` | `C11/C++20` | Bitmask `16`: empacota `MOESLAB1` não-contíguo `gate_up` antes de `down` para exercitar Split-Blob `pread` |
| `SCAR_TEST_QW4_FIX_NO_HC_NO_NORM` | `native/tests/poc/scar_qw4_test_fixture.h` | `C11/C++20` | Bitmask `32`: omite `HC` + `INPUT_NORM` + `POST_ATTN_NORM` para exercitar `norm_in == d_batch_h_state @ norm_in_off > 0` |
| `SCAR_TEST_QW4_FIX_LEGACY_V1_CODECS` | `native/tests/poc/scar_qw4_test_fixture.h` | `C11/C++20` | Bitmask `4096`: emite explicitamente codecs legados v1 (`0/3/4/8`) para testes de fronteira `V1=0` fail-closed e `V1=1` compat |
| `scar_test_qw4_build_active_pareto_v3_fixture` | `native/tests/poc/scar_qw4_test_fixture.h` | `C11/C++20` | Construtor sintético Active-Pareto v3 (`D=512, INTER=512`, codecs ativos `{1,2,5,6,7,9+SCALE_TILE512}`, `RAW_FP16`, `HC-INT4`, `.uscar v2`) para paridade `0.0-ULP` cross-build `V1=0==V1=1` |

### Estado 2 — Uso Único em Header/Shader Compartilhado (`<= 1` consumidor ativo)

| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `scar_test_qw4_pack_e8h14b_pure_tile512` | `native/tests/poc/scar_qw4_test_fixture.h` | Empacotador sintético `E8H_14B_PURE` + `FWHT_WIDE` + `SCALE_TILE512`, `1×` em `scar_test_qw4_build_active_pareto_v3_fixture` |
| `Qw4MtlLruState` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | Declaração opaca do estado legado v1 LRU (definida exclusivamente em `v1/scar_qw4_metal_lru_v1.mm`) |
| `Qw4MtlRawSlot` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | Descritor Metal de tensor bruto FP16/FP32 em `Qw4MtlLayer` (`1` TU consumidor `scar_qw4_metal.mm`) |
| `Qw4MtlMatSlot` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | Descritor Metal de matriz `SC2D_BLOB`/`RAW_FP16` em `Qw4MtlLayer` (`1` TU consumidor `scar_qw4_metal.mm`) |
| `Qw4MtlSpecArena` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | Arena shadow especulativa lazy Zero-SCache-Clone (`1` TU consumidor `scar_qw4_metal.mm`) |
| `qw4_gemv_num_tiles` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | Wrapper de contagem de tiles sobre `scar_core_qw4_gemv_num_tiles` (`scar_qw4_metal.mm`) |
| `qw4_gp_can_use_prep_blk64` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | Predicado de despacho zero-SRAM `prep_tiles_blk64` (`scar_qw4_metal.mm`) |
| `qw4_can_use_i4_sgm_batch` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | Predicado SGM para GEMM denso (`scar_qw4_metal.mm`) |
| `qw4_gp_can_use_i4_sgm` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | Predicado de elegibilidade de `ScarGpuBlockGemvParams` para SGM (`scar_qw4_metal.mm`) |
| `qw4_gp_needs_x_col` | `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | Predicado de necessidade de `d_x_col` (`scar_rank > 0 || num_col_spikes > 0`, `scar_qw4_metal.mm`) |

### Estado 3 — Dívida DRY Aberta

- **0 itens.**
