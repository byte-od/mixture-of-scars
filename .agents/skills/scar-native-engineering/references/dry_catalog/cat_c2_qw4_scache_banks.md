# Categoria C2 — `SCache MH` Qwen4-SCache (`ScarRingBank`, `BiorthogonalDualWheel`, `Online RRR` & Poda)

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `C2`** · **`125` Estado 1 + `15` Estado 2 = `140` símbolos (`0` Estado 3)**

## Categoria C2 — `SCache MH` Qwen4-SCache (`ScarRingBank`, `BiorthogonalDualWheel`, `Online RRR` & Poda)

### Estado 1 — Canônico Compartilhado (Reuso Obrigatório, Zero Bypass)
| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `scar_core_so2_inv_freq_base_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Frequência inversa planar `SO(2)` parametrizada em `base_freq` (`scar_core_proper_time_inv_freq_f32` + `scar_qw4_engine_cpu.c` + `scar_infer_shaders.metal`) |
| `scar_core_qw4_so2_eff_dim` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Dimensão efetiva par `min(cfg_so2_dim, head_dim) & ~1u` de fase planar `SO(2)` em `SCache MH` (C99 + Metal MSL + testes) |
| `SCAR_QW4_SO2_BASE_FREQ_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Base de frequência `1.0e7f` padrão Qwen4 `SO(2)` (`scar_qw4_engine.h` + `test_metal_phase1.mm`) |
| `SCAR_QW4_SCACHE_RING_BETA_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Escala de curvatura `0.5f` do `SlidingRing` `Tsallis-1.5` (`scar_qw4_engine.h` + `scar_infer_shaders.metal` + `scar_qw4_infer.c`) |
| `SCAR_QW4_SCACHE_RING_BETA_MAX_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto fail-closed `4.0f` de `scache_ring_beta` (`scar_qw4_engine.h` + `scar_qw4_infer.c`) |
| `SCAR_QW4_BIORTH_DEDUP_COS_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limiar `0.985f` de deduplicação não-corruptiva per-head no `BiorthogonalDualWheel` (`scar_qw4_engine_cpu.c` + `scar_infer_shaders.metal`) |
| `SCAR_QW4_MIN_BIORTH_SLOTS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso canônico `4u` de slots da roda dupla biortogonal Qw4 (`scar_qw4_engine.h` + `scar_qw4_infer.c` + testes) |
| `SCAR_QW4_MAX_SINK_LEN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto canônico `8u` de attention sinks fixados na Wave L1 (`scar_qw4_engine.h` + `scar_infer_shaders.metal` + `scar_qw4_infer.c`) |
| `SCAR_QW4_MAX_JOINT_SLOTS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `2568u` (`2048+8+512`) do simplex conjunto competitivo `Tsallis-1.5` (`scar_qw4_engine_cpu.c` + `scar_infer_shaders.metal` + `scar_qw4_cuda.cu`, Wave 2D-0) |
| `SCAR_QW4_BIORTH_SAL_CAP_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `1.50f` de saliência estrutural `Biorth` Wave L1 (`scar_math_2e_core.inc` + `scar_qw4_containers.c` + `test_c99_phase0.c`) |
| `scar_core_qw4_biorth_recall_boost_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Reforço Law-7 fail-closed de saliência em hit de recall `Biorth` (`C99` + `Metal MSL` + `CUDA` + Gate 30, Step 2C) |
| `SCAR_QW4_RING_ATTN_MIN_AGE` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Idade mínima `16u` no `SlidingRing` para acumular atenção `Q15` não-local (`scar_qw4_engine_cpu.c` + `scar_infer_shaders.metal`) |
| `SCAR_QW4_Q15_BASE_SCALE_U32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Escala inteira base `32768u` (`Q15`) para acumulação determinística de atenção |
| `SCAR_QW4_SC_META_HDR_LEN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Cabeçalho fixo `8u` `uint32` do buffer GPU `d_sc_meta` (`scar_math_2e_core.inc` + `scar_infer_shaders.metal`) |
| `SCAR_QW4_SC_META_PER_KV` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Stride `4u` `uint32` por cabeça KV em `d_sc_meta` (`scar_math_2e_core.inc` + `scar_infer_shaders.metal`) |
| `SCAR_QW4_SC_META_INNOV_IDX` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice `3u` de `scache_innovation` em `d_sc_meta` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `scar_core_qw4_q15_unit_u32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Quantum inteiro `Q15` overflow-safe por razão `gqa_rep` (`C99` + `Metal MSL` + testes) |
| `scar_core_qw4_prob_to_q15_u32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Conversor determinístico `NaN`-safe `p -> Q15` (`C99` + `Metal MSL` + testes) |
| `scar_core_qw4_attn_sat_sal_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Saliência racional $C^1$ saturada pela atenção não-local `Q15` em `[0.80, 1.35]` (`C99` + `Metal MSL` + testes) |
| `scar_core_qw4_biorth_base_sal_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Saliência base geométrica combinando `s_attn` e surpresa WY `surp` (`C99` + `Metal MSL` + testes) |
| `scar_core_qw4_biorth_age_factor_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Fator de idade racional $C^1$ não-apodrecente em `(0.90, 1.00]` parametrizado por `sal_decay` (`C99` + `Metal MSL` + testes) |
| `scar_core_qw4_loo_uniqueness_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Unicidade ortogonal exata ridge Behrens–Scharf LOO `1 / sqrt((G+lambda I)^-1_mm)` em `[0, 1]` (`C99` + `Metal MSL` + testes) |
| `scar_core_qw4_wfast_gate_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Portão complementar epistêmico `0.08 * (1 - p_max)` de `W_fast` (`C99` + `Metal MSL` + testes) |
| `scar_core_qw4_biorth_ridge_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Ridge adaptativo de Gram Cholesky (`5e-3f` quando `bcnt > hd`, else `1e-3f`; `C99` + `Metal MSL` + testes) |
| `scar_core_qw4_sc_meta_len` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Tamanho `8 + 4 * n_kv` do buffer `d_sc_meta` (`scar_qw4_metal.mm` + testes) |
| `SCAR_QW4_SC_META_BIORTH_EVICT_IDX` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice de cabeçalho `5u` de `d_sc_meta` sinalizando `evict_flag` entre 6a (`k_qw4_scache_mh_update`) e 6b (`k_qw4_scache_mh_biorth_update`) |
| `SCAR_QW4_SC_META_KV_BCNT_OFF` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset `0u` de `bcnt` no bloco por cabeça KV de `d_sc_meta` (`scar_qw4_containers.c` + `scar_infer_shaders.metal`) |
| `SCAR_QW4_SC_META_KV_SEMA_OFF` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset `1u` de `surp_ema` (bits f32) no bloco por cabeça KV de `d_sc_meta` (`scar_qw4_containers.c` + `scar_infer_shaders.metal`) |
| `SCAR_QW4_SC_META_KV_GINV_VALID_OFF` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset `2u` da flag de validade de `G_inv` (`0` = reconstruir via Cholesky, `1` = Woodbury pronto; zerado em `SCARQW4S` load) |
| `SCAR_QW4_SC_META_KV_GINV_WRITES_OFF` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset `3u` do contador de escritas Woodbury de `G_inv` (dispara refresh periódico Cholesky a cada `64` escritas) |
| `scar_core_qw4_biorth_woodbury_alpha_ok_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Predicado canônico fail-closed do denominador de Schur `alpha >= 0.25 * lam` para atualização Woodbury $\mathcal{O}(M^2)$ (`Metal MSL` + `test_metal_phase1.mm`) |
| `scar_core_qw4_biorth_woodbury_diag_ok_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Predicado canônico fail-closed da diagonal `(G_inv)_{ii} in (0, 1.25 / lam]` para saúde de Woodbury (`Metal MSL` + `CUDA` + `test_metal_phase1.mm`) |
| `scar_core_qw4_biorth_woodbury_offdiag_ok_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Predicado canônico fail-closed Cauchy–Schwarz SPD fora da diagonal `|(G_inv)_{ij}| <= 1.25 / lam` para saúde de Woodbury (`Metal MSL` + `test_metal_phase1.mm`) |
| `SCAR_QW4_BIORTH_WOODBURY_DIAG_MAX_RATIO_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Fator de margem `1.25f` sobre `1/lam` nos predicados SPD diagonal e fora-da-diagonal de Woodbury (`scar_core_qw4_biorth_woodbury_{diag,offdiag}_ok_f32`) |
| `scar_core_qw4_biorth_dd_is_normal_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Predicado canônico Law-7 `[2^-24, 1e6] U {0}` para caminho rápido 48-bit DD de Gram/Polos Biorth (`Metal MSL` + `test_metal_phase1.mm`) |
| `SCAR_QW4_USCAR_INJ_SCALE_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Escala de injeção `.uscar v2` (`0.5f`) compartilhada entre C99 (`scar_qw4_engine_cpu.c`) e Metal (`k_qw4_elem_op` `mode==5u`, Wave D1) |
| `SCAR_QW4_USCAR_TARGET_GAIN_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto trust-region RMS (`0.25f`) de alvos causais `remember_tokens` (C99 + Metal, Wave D1) |
| `SCAR_QW4_USCAR_REMEMBER_KAPPA_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limiar cosseno padrão (`0.25f`) de cartuchos Online RRR (`scar_qw4_agent.c` + C99 + Metal, Wave D1) |
| `SCAR_QW4_USCAR_RIDGE_LAMBDA_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Regularização ridge padrão (`0.05f`) de cartuchos Online RRR (`scar_qw4_agent.c` + C99 + Metal, Wave D1) |
| `SCAR_QW4_USCAR_MAX_OBS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `64u` de observações Online RRR garantindo caminho Dual Thin-QR `< 3 ms` em `D=2048` (C99 + Metal, Wave D1) |
| `SCAR_QW4_USCAR_DEFAULT_RANK` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Posto padrão `8u` de cartuchos `.uscar v2` (`scar_qw4_agent.c` + `tool_common.h` + C99 + Metal, Wave D1) |
| `SCAR_QW4_SC_USCAR_BIT_QUERY` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Bit `1u` de `ScarGpuQw4ScacheParams.has_uscar` habilitando cálculo `qu_D` (MSL + Metal, Wave D1) |
| `SCAR_QW4_SC_USCAR_BIT_DRAIN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Bit `2u` de `ScarGpuQw4ScacheParams.has_uscar` habilitando gravação Zero-Sync de evicções Biorth (MSL + Metal, Wave D1) |
| `SCAR_QW4_RRR_DRAIN_RING_CAP` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Capacidade saturante por cabeça KV (`64u`) do anel de drain `Biorth -> .uscar v2` (C99 + MSL + Metal, Wave D1) |
| `SCAR_QW4_RRR_DRAIN_MIN_BATCH` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Lote mínimo padrão (`8u`) para disparo de drain Online RRR (C99 + Metal + `scar_qw4_serve.c`, Wave D1) |
| `SCAR_QW4_RRR_DRAIN_RING_HASHES` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Número de hashes rotativos (`8u`) do anel de drain automático (C99 + Metal, Wave D1) |
| `SCAR_QW4_RRR_DRAIN_HASH_BASE` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Base reservada `0x5252524452414940ULL` de cartuchos auto-RRR (C99 + Metal + `scar_qw4_agent.c` + testes, Wave D1) |
| `SCAR_QW4_RRR_DRAIN_HASH_MASK` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Máscara `0xFFFFFFFFFFFFFFF8ULL` de proteção do namespace reservado auto-RRR (`scar_qw4_agent.c` + testes, Wave D1) |
| `scar_core_qw4_uscar_anchor_sc_ord` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Camada âncora canônica a `3/4` de profundidade (`(3*(N-1))/4`, C99 + Metal, Wave D1) |
| `UScarStatsV2` | `native/include/scar_api.h` | C11 / C++20 | Struct de estatísticas Law-1 verificadas de store `.uscar v2` (`scar_uscar_v2.c` + C99 + Metal + `serve` + testes, Wave D1) |
| `uscar_v2_get_stats` | `native/include/scar_api.h` | C11 / C++20 | Consulta fail-closed de `UScarStatsV2` + `state_fp` (`scar_uscar_v2.c` + C99 + Metal + testes, Wave D1) |
| `scar_qw4_build_causal_fact_targets_f32` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Síntese causal de alvos por média-sufixo linear + teto RMS trust-region (zero Softmax/exp; `scar_qw4_containers.c` + C99 + Metal + testes, Wave D1) |
| `scar_qw4_gqa_lift_kv_to_d_f32` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Elevação adjunta GQA `(k_ev, v_ev) -> (q_D, y_D)` normalizada `2^E` (`scar_qw4_containers.c` + Gate 30, Wave D1) |
| `SCAR_QW4_USCAR_REMEMBER_MAX_TOKENS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `1024u` de tokens em `remember_tokens` (C99 + Metal + `serve`, Wave D1) |
| `scar_core_qw4_rrr_drain_rec_floats` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Stride único `2*hd + 2` de registro do anel drain Biorth (C99 + Metal + MSL, Wave D1) |
| `scar_core_qw4_uscar_cap_row_floats` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Stride único `2*D + 4` de linha de captura Online RRR (Metal + MSL, Wave D1) |
| `scar_qw4_drain_biorth_ring_to_uscar` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Helper único de drain Biorth -> `.uscar v2` + proteção full-store (`scar_qw4_containers.c` + C99 + Metal + CUDA, Wave D1/2B) |
| `SCAR_QW4_WFAST_LR_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Taxa fixa `0.25f` de atualização `W_fast` em `SCache MH` (`C99` + `MSL` + `CUDA`, Step 2B) |
| `scar_core_qw4_biorth_sal_ema_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | EMA canônico de saliência `BiorthogonalDualWheel` (`C99` + `MSL` + `CUDA`, Step 2B) |
| `scar_core_qw4_ring_age_u32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Idade circular exata de slot no `SlidingRing` (`C99` + `MSL` + `CUDA`, Step 2B) |
| `SCAR_QW4_BIORTH_WOODBURY_REFRESH_PERIOD` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Período `64u` de refresh Cholesky anti-drift de `G_inv` (`MSL` + `CUDA`, promovido Step 2B) |
| `SCAR_QW4_MAX_RING_BANKS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto canônico `8u` de bancos `ScarRingBank` disjuntos (`scar_qw4_engine.h` + `scar_qw4_containers.c` + `MSL` + `CUDA`, Wave 2D-0) |
| `SCAR_QW4_MAX_BIORTH_TOTAL_SLOTS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto total `512u` de slots Biorth agregados entre baldes (`scar_math_2e_core.inc` + `MSL` + `CUDA`, Wave 2D-0) |
| `SCAR_QW4_STATE_MAX_ATTN_Q15` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto saturante `1u << 30` de atenção Q15 anti-wrap (`scar_qw4_containers.c` + `MSL` + `CUDA` + Gate 31, Wave 2D-0) |
| `SCAR_QW4_BANK_EPHEMERAL` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Flag `0x01u` de banco efêmero (`0 B` em `SCARQW4S v2`, proíbe `PROMOTE`, Wave 2D-0) |
| `SCAR_QW4_BANK_PROMOTE` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Flag `0x02u` habilitando promoção de evicção do banco para `W_fast`/`Biorth`/`.uscar` (`C99` + `MSL` + `CUDA`, Wave 2D-0) |
| `SCAR_QW4_BANK_ACTIVE_MASK` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Máscara `EPHEMERAL \| PROMOTE \| ELASTIC \| SUPERSEDE \| FREEZE_ONCE` de políticas ativas fail-closed (Wave 2D-3) |
| `SCAR_QW4_BANK_ELASTIC` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Flag `0x04u` de evicção elástica 2-Zonas em Bank 0 (`C99` + `MSL` + `CUDA` + `scar_qw4_containers.c` + Gate 34, Wave 2D-3) |
| `SCAR_QW4_ELASTIC_MIN_CAP` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Capacidade mínima `16u` de Bank 0 para modo elástico 2-Zonas (`scar_qw4_engine.h` + `scar_qw4_containers.c` + Gate 34, Wave 2D-3) |
| `SCAR_QW4_MAX_BIORTH_BUCKET_SLOTS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `256u` por balde Biorth mantendo `6b <= 16 KiB` (`scar_math_2e_core.inc` + `MSL` + `CUDA`, Wave 2D-3) |
| `SCAR_QW4_MAX_BIORTH_BUCKETS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `4u` baldes ortogonais Walsh–Rademacher Biorth (`C99` + `MSL` + `CUDA` + `tool_common.h`, Wave 2D-3) |
| `SCAR_QW4_SC_CTRL_RING_ELASTIC` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Bit `0x04u` de `bank_ctrl_flags` sinalizando 2-Zonas elástico Bank 0 (`scar_math_2e_core.inc`, Wave 2D-3) |
| `scar_core_qw4_bank_ctrl_elastic` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Extrator `ring_elastic` de `bank_ctrl_flags` (`MSL` + `CUDA`, Wave 2D-3) |
| `scar_core_qw4_ring_aux_has_birth` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Predicado único `(nb >= 2 \|\| is_elastic)` de alocação/leitura de `ring_birth` (`C99` + `Metal` + `MSL` + `CUDA`, Wave 2D-3) |
| `scar_core_qw4_biorth_geom_valid` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Validador único `kb ∈ {1,2,4}` + `biorth_slots % kb == 0` + `b_sub ∈ [4,256]` (`scar_qw4_{engine,internal}.h` + `scar_qw4_{containers,agent}.c`, Wave 2D-3) |
| `scar_core_qw4_elastic_tail_len` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Cauda FIFO protegida exata `(cap >= 16) ? (cap >> 2) : 0u` do modo elástico 2-Zonas (`C99` + `MSL` + `CUDA` + `scar_qw4_containers.c` + Gate 34, Wave 2D-3) |
| `scar_core_qw4_walsh_sign0_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Sinal Walsh–Rademacher ortogonal 0 (`+1/-1`) para particionamento de balde Biorth (`C99` + `MSL` + `CUDA` + Gate 34, Wave 2D-3) |
| `scar_core_qw4_walsh_sign1_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Sinal Walsh–Rademacher ortogonal 1 (`+1/-1`) para particionamento 4-baldes Biorth (`C99` + `MSL` + `CUDA` + Gate 34, Wave 2D-3) |
| `scar_core_qw4_biorth_bucket_from_proj` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Mapeador determinístico `(p0, p1, kb) -> bk` sem PRNG (`C99` + `MSL` + `CUDA` + Gate 34, Wave 2D-3) |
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
| `scar_core_qw4_q15_sat_add_u32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Soma Q15 saturada overflow-free `<= 1u << 30`, comutativa/associativa (`C99` + `MSL` + `CUDA` + Gate 31, Wave 2D-0) |
| `scar_core_qw4_ring_birth_age_u32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Idade global exata via `ring_birth[gslot]` para bancos não-consecutivos (`C99` + `MSL` + `CUDA` + Gate 31, Wave 2D-0) |
| `ScarQw4RingBankSpec` | `native/include/scar_gpu_abi_structs.inc` | C11 / C++20 / CUDA / MSL | Descritor ABI 16B de `ScarRingBank` (`offset, cap, policy_flags, pad0`) compartilhado em todos os backends e `SCARQW4S v2` (Wave 2D-0) |

### Estado 2 — Uso Único (`<= 1` uso direto ou `1` TU local, Alvo de Promoção Definido)
| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `SCAR_QW4_BIORTH_SPAN_MOM_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (momento causal FIR `0.70f`, `1×` interno em `scar_core_qw4_biorth_sal_ema_f32`; promover no 2º uso direto) |
| `SCAR_QW4_BIORTH_RECALL_BOOST_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (reforço suave `0.05f`, `1×` interno em `scar_core_qw4_biorth_recall_boost_f32`; promover no 2º uso direto) |
| `SCAR_QW4_WF_UNCERT_GAIN_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`0.08f`, `1×` em `scar_core_qw4_wfast_gate_f32`; promover no 2º consumidor direto) |
| `SCAR_QW4_BIORTH_WOODBURY_ALPHA_MIN_RATIO_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`0.25f`, `1×` em `scar_core_qw4_biorth_woodbury_alpha_ok_f32`) |
| `SCAR_QW4_BIORTH_DD_ABS_MAX_BITS` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`0x49742400u` = `1e6f`, `1×` em `scar_core_qw4_biorth_dd_is_normal_f32`) |
| `SCAR_QW4_RRR_DRAIN_REC_META_FLOATS` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`2u`, `1×` em `scar_core_qw4_rrr_drain_rec_floats`, Wave D1) |
| `SCAR_QW4_USCAR_CAP_ROW_PAD_FLOATS` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`4u`, `1×` em `scar_core_qw4_uscar_cap_row_floats`, Wave D1) |
| `SCAR_QW4_USCAR_DRAIN_GAIN_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`0.20f`, `1×` em `scar_qw4_drain_biorth_ring_to_uscar`, Wave D1) |
| `SCAR_QW4_DEFAULT_CLI_BIORTH_SLOTS` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (padrão CLI `256u`, Wave 2D-0) |
| `SCAR_QW4_BANK_KNOWN_MASK` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (máscara completa `0x1Fu` de políticas `ScarRingBank`) |
| `SCAR_QW4_REACTIVE_MAX_PEN_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (teto `8.0f` de penalidade reativa, `1×` em `scar_qw4_reactive_pen_f32`, Wave 2D-3) |
| `SCAR_QW4_SC_META_BSPEC_PAD_OFF` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (offset `3u` de `pad0` no espelho `bank_spec` de `d_sc_meta`, reservado para Etapas 2D-2/2D-3) |
| `SCAR_QW4_ROUTE_KNOWN_MASK` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (máscara `0xC7u` de bits válidos em `route_ids[]`, `1×` em `scar_qw4_validate_route_step`, Wave 2D-2) |
| `scar_core_qw4_bank_ctrl_clear_mask` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (extrator `clear_mask` de `bank_ctrl_flags`, `1×` em `k_qw4_scache_bank_clear` CUDA, Wave 2D-2) |
| `scar_core_qw4_pack_samp_cycle_meta` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (empacotador `(rpos, cyc_period)` em `ScarGpuQw4SampleParams.cycle_meta`, `1×` em `scar_qw4_init_gpu_sample_params`, Wave 2D-3) |

### Estado 3 — Dívida DRY Aberta
- **0 itens.**
