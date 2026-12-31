# Catálogo DRY — PoC Qwen4 (Paper 2b) — `scar_qw4_math.inc` (`SCache MH`, `ScarRingBank`, `Biorth`, Exp 5 & 2^E Math)

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `POC1`** · **`229` Estado 1 + `21` Estado 2 = `250` símbolos (`0` Estado 3)**

### Estado 1 — Canônico Compartilhado (`>= 2` usos ativos)

| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `SCAR_QW4_WFAST_MAX_SUB_D` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto canônico `256u` da sub-dimensão isotrópica `W_fast` (`256x256` full-head na PoC Qwen4) |
| `scar_core_qw4_wfast_alpha_uniform_f32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Decaimento uniforme isotrópico $2^E$ ($\tau = 8192 = 2^{13}$) de `W_fast` (zero rotação intra-cabeça) |
| `scar_core_qw4_wfast_surp_2e_f32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Surpresa Pitagórica Law-7 $2^E$ invariante a escala $\text{clamp}_1(\sqrt{\|e\|^2/(\|v\|^2+\|p\|^2)})$ (`AGX-FTZ` imune) |
| `scar_core_qw4_clamp_sal_decay_f32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Clamp canônico `[0.9f, 0.99999f]` de `sal_decay` Qw4 |
| `SCAR_QW4_EMPTY_EXP_SENTINEL` | `native/include/ai/poc/scar_qw4_math.inc` | All | Sentinela `-1000000` de expoente vazio em Block-GEMV/GEMM `2^E` |
| `SCAR_QW4_EMPTY_EXP_FLOOR` | `native/include/ai/poc/scar_qw4_math.inc` | All | Piso `-999999` separando expoentes reais de sentinela vazio |
| `SCAR_QW4_RAW_ACT_NONE` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `0u` sem ativação em GEMV/GEMM FP16 bruto |
| `SCAR_QW4_RAW_ACT_C1_LOGISTIC` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `1u` ativação logística $C^1$ em GEMV/GEMM FP16 bruto |
| `SCAR_QW4_RAW_ACT_C1_X_LOGISTIC` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `2u` ativação $x \cdot \sigma_{C^1}(x)$ em GEMV/GEMM FP16 bruto |
| `SCAR_QW4_RAW_ACT_TWO_C1_LOGISTIC` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `3u` ativação $2 \cdot \sigma_{C^1}(x)$ em GEMV/GEMM FP16 bruto |
| `SCAR_QW4_RAW_ACT_HC4_CONTRACT` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `4u` de fusão `B=1` `hc_up + HC_CONTRACT` em `k_qw4_raw_f16_gemv` (`0` escrita/leitura `d_work_c`, `0.0-ULP`) |
| `scar_core_qw4_hc4_contract_2e_f32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Contração 4-streams Hyper-Connection `0.0-ULP` (fast-path associativo par-a-par + fallback `2^E` Sterbenz–Dekker FTZ-imune) |
| `scar_core_qw4_apply_raw_act_f32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Aplicador único de ativação `SCAR_QW4_RAW_ACT_*` |
| `scar_core_qw4_deltanet_gates_f32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Portas `DeltaNet` `alpha`/`beta` $C^1$ zero-`exp` |
| `SCAR_QW4_RING_FP16_EXP_MIN` | `native/include/ai/poc/scar_qw4_math.inc` | All | Piso `-161` de expoente `2^E` de `Ring K/V FP16` cobrindo subnormais `2^-149` |
| `SCAR_QW4_RING_FP16_EXP_MAX` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto `115` de expoente `2^E` de `Ring K/V FP16` cobrindo `±FLT_MAX` |
| `SCAR_QW4_RING_FP16_CEIL_ABS_U16` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto `0x6FFFu` (`8188`) em `e_store==115` prevenindo carry RNE para `+Inf` em `±FLT_MAX` |
| `scar_core_qw4_ring_fp16_max_abs_u16` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto exato `|h|` dependente de `e_store` (`0x6FFF` em `115`, `0x7000` em `<115`) |
| `scar_core_qw4_ring_fp16_exp_from_amax_u32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator puro-bits de `e_store` por `(slot, hkv)` imune a DAZ/FTZ |
| `scar_core_qw4_ring_fp16_encode_elem_u16` | `native/include/ai/poc/scar_qw4_math.inc` | All | Codificador `2^E` FP16 de elemento de `Ring K/V` |
| `scar_core_qw4_ring_fp16_decode_elem_f32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Decodificador `2^E` FP16 -> FP32 puro-inteiro |
| `scar_core_qw4_ring_fp16_pack_exp_u32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Empacotador `(k_exp, v_exp)` 2×int16 -> `uint32_t` |
| `scar_core_qw4_ring_fp16_unpack_k_exp` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator portátil com extensão de sinal de `k_exp` |
| `scar_core_qw4_ring_fp16_unpack_v_exp` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator portátil com extensão de sinal de `v_exp` |
| `SCAR_QW4_SO2_BASE_FREQ_F32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Base de frequência `1.0e7f` padrão Qwen4 `SO(2)` |
| `SCAR_QW4_SCACHE_RING_BETA_F32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Escala de curvatura `0.5f` do `SlidingRing` `Tsallis-1.5` |
| `SCAR_QW4_SCACHE_RING_BETA_MAX_F32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto fail-closed `4.0f` de `scache_ring_beta` |
| `SCAR_QW4_BIORTH_DEDUP_COS_F32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Limiar `0.985f` de deduplicação não-corruptiva per-head no `BiorthogonalDualWheel` |
| `SCAR_QW4_BIORTH_DEDUP_VCOS_F32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Limiar cosseno de valor `0.95f` para dedup guardado por valor no Biorth |
| `SCAR_QW4_MIN_BIORTH_SLOTS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Piso canônico `4u` de slots da roda dupla biortogonal Qw4 |
| `SCAR_QW4_MAX_SINK_LEN` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto canônico `8u` de attention sinks fixados |
| `SCAR_QW4_MAX_JOINT_SLOTS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto `10248u` (`2048+8+8192`) do simplex conjunto competitivo `Tsallis-1.5` |
| `SCAR_QW4_MAX_BIORTH_TOTAL_SLOTS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto total `8192u` de slots Biorth agregados entre `<= 128` baldes |
| `SCAR_QW4_MAX_BIORTH_BUCKET_SLOTS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto `512u` por balde Biorth sob Wave L1 Local-16 (zero `G^{-1}`, `6b` SRAM `6.61 KiB`) |
| `scar_core_qw4_biorth_find_victim` | `native/include/ai/poc/scar_qw4_math.inc` | All | Buscador único 1-passo de vítima global `worst` + 2º menor `sec_score` para evicção preguiçosa Local-16 (C99/Metal/CUDA, fail-safe `b_sub==0`) |
| `SCAR_QW4_MAX_BIORTH_BUCKETS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto `128u` baldes ortogonais Walsh–Rademacher `H_8` completos |
| `SCAR_QW4_BIORTH_SAL_CAP_F32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto `1.50f` de saliência estrutural `Biorth` |
| `SCAR_QW4_BIORTH_RECALL_BOOST_F32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Reforço suave `0.01f` em hit de recall `Biorth` |
| `SCAR_QW4_BIORTH_RECALL_CAP_F32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto anti-freeze `1.40f` de reforço por recall |
| `SCAR_QW4_BIORTH_AGE_FLOOR_F32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Piso não-apodrecente `0.85f` do fator racional de idade |
| `scar_core_qw4_biorth_recall_boost_f32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Reforço Law-7 fail-closed de saliência em hit de recall `Biorth` |
| `SCAR_QW4_RING_ATTN_MIN_AGE` | `native/include/ai/poc/scar_qw4_math.inc` | All | Idade de peso pleno `16u` da rampa inteira `[4..16]` de atenção `Q15` não-local no `SlidingRing` |
| `SCAR_QW4_Q15_BASE_SCALE_U32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Escala inteira base `32768u` (`Q15`) para acumulação determinística de atenção |
| `SCAR_QW4_STATE_MAX_ATTN_Q15` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto saturante `1u << 30` de atenção Q15 anti-wrap |
| `scar_core_qw4_q15_unit_u32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Quantum inteiro `Q15` overflow-safe por razão `gqa_rep` |
| `scar_core_qw4_prob_to_q15_u32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Conversor determinístico `NaN`-safe `p -> Q15` |
| `scar_core_qw4_q15_sat_add_u32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Soma Q15 saturada overflow-free `<= 1u << 30`, comutativa/associativa |
| `scar_core_qw4_attn_sat_sal_f32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Saliência racional $C^1$ saturada pela atenção não-local `Q15` em `[0.80, 1.35]` |
| `scar_core_qw4_biorth_base_sal_f32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Saliência base geométrica combinando `s_attn` e surpresa WY `surp` |
| `scar_core_qw4_biorth_sal_ema_f32` | `native/include/ai/poc/scar_qw4_math.inc` | All | EMA canônico de saliência `BiorthogonalDualWheel` |
| `scar_core_qw4_biorth_age_factor_f32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Fator de idade racional $C^1$ não-apodrecente em `(0.85, 1.00]` parametrizado por `sal_decay` |
| `scar_core_qw4_wfast_disp_gate_f32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Portão de dispersão `Tsallis-1.5` sink-excluído `0.25 * (1 - p_ns_32 / p_ns^{3/2})^2` (zero `log()`, AGX-FTZ imune) |
| `SCAR_QW4_WFAST_DISP_GAIN_F32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Ganho máximo `0.25f` de gist associativo `W_fast` sob contexto disperso |
| `scar_core_qw4_biorth_nope_enabled` | `native/include/ai/poc/scar_qw4_math.inc` | All | Predicado canônico de ativação NoPE `hd > rot_dim && hd - rot_dim >= 32` sem underflow |
| `SCAR_QW4_BIORTH_MUT_NOPE_MIN_N2_F32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Piso `0.05f` de energia NoPE `||k_nope||_2^2` prevenindo falsos positivos `0/0` |
| `SCAR_QW4_BIORTH_MUT_VCOS_MAX_F32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto `0.80f` de cosseno de valor para confirmar mutação factual real antes de substituir in-place o slot antigo |
| `SCAR_QW4_BIORTH_MUT_NOPE_COS_F32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Limiar cosseno NoPE `0.975f` de superseding factual in-place no `BiorthogonalDualWheel` (`C99/Metal/CUDA`) |
| `scar_core_qw4_biorth_supersede_eligible_ex_f32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Predicado único latency-invariant de supersede in-place por idade relativa + guarda de frase (`<=12` -> exato `1.0x`, `>12` -> `age*0.75x`, `2^E` sem clamp) |
| `SCAR_QW4_WFAST_LR_F32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Taxa fixa `0.25f` de atualização `W_fast` em `SCache MH` |
| `scar_core_qw4_biorth_ridge_f32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Ridge adaptativo de Gram Local-16 (`5e-3f` quando `bcnt > gram_dim`, else `1e-3f`) |
| `scar_core_qw4_biorth_all_full` | `native/include/ai/poc/scar_qw4_math.inc` | All | Predicado $\mathcal{O}(1)$ `kb <= 1 \|\| bcnt == kb * b_sub` dispensando mapeamento de baldes |
| `scar_core_qw4_biorth_geom_valid` | `native/include/ai/poc/scar_qw4_math.inc` | All | Validador único `kb ∈ {1..128}` potência de 2 + `biorth_slots % kb == 0` + `b_sub ∈ [4,512]` |
| `scar_core_qw4_biorth_buckets_valid` | `native/include/ai/poc/scar_qw4_math.inc` | All | Predicado único potência de 2 em `[1, SCAR_QW4_MAX_BIORTH_BUCKETS]` |
| `scar_core_qw4_biorth_bucket_from_proj` | `native/include/ai/poc/scar_qw4_math.inc` | All | Mapeador determinístico `(p0..p6, kb) -> bk` sem PRNG para `kb ∈ {1..128}` |
| `scar_core_qw4_biorth_route_c_start` | `native/include/ai/poc/scar_qw4_math.inc` | All | Canal inicial `SO(2)`-invariante `NoPE` (`rot_dim` quando `hd - rot_dim >= 32`, senão `0u`) para roteamento `H_8` |
| `scar_core_qw4_biorth_route_bucket_ex_f32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Roteador único `H_8` completo 7-caracteres sobre `[c_start..hd-1]` invariante a tempo próprio `SO(2)` |
| `scar_core_qw4_auto_biorth_buckets` | `native/include/ai/poc/scar_qw4_math.inc` | All | Derivador determinístico Wave L1 de `biorth_buckets` (`kb=1` até `512` slots sob Local-16; menor pot-2 mantendo `b_sub <= 512` acima de `512`: `1024->2, 4096->8, 8192->16`) |
| `scar_core_qw4_repulsion_pen_f32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Penalidade de repulsão pré-temperatura não-empilhada (`max(al_pen, r_pen)` 1× por token, 0 empilhamento 3×, C99/Metal/CUDA — Exp 5) |
| `scar_core_qw4_map_biorth_slot_pref` | `native/include/ai/poc/scar_qw4_math.inc` | All | Busca binária $\mathcal{O}(\log_2 k_b)$ compartilhada sobre prefix-sum `bpref[kb+1]` para mapeamento linear -> `(bk, m_loc)` |
| `SCAR_QW4_SC_CTRL_BIORTH_FP16` | `native/include/ai/poc/scar_qw4_math.inc` | All | Bit `0x08u` de `bank_ctrl_flags` habilitando `BIORTH_FP16` |
| `SCAR_QW4_SC_CTRL_CHUNK_BIT` | `native/include/ai/poc/scar_qw4_math.inc` | All | Bit `0x01000000u` (bit 24) de `bank_ctrl_flags` habilitando `SCache` chunked paralelo `T_chunk <= 64` |
| `SCAR_QW4_SC_CTRL_Q_PRE_F16` | `native/include/ai/poc/scar_qw4_math.inc` | All | Bit `0x02000000u` (bit 25) de `bank_ctrl_flags` habilitando leitura de `[q_meta \| q_f16]` pré-quantizado em `6p` |
| `SCAR_QW4_Q_PRE_F16_MIN_HD` | `native/include/ai/poc/scar_qw4_math.inc` | All | Piso exato `4u` de `head_dim` garantindo `[q_meta \| q_f16] <= 4*t_cnt*n_q*hd` dentro de `d_work_e + o0_off` |
| `SCAR_QW4_SO2_PREP_QPRE_F16_BIT` | `native/include/ai/poc/scar_qw4_math.inc` | All | Bit `0x80000000u` (bit 31) de `ScarGpuQw4ElemParams.aux1` habilitando pré-quantização `q_f16` fundida em `SCACHE_PREP_Q_SO2` |
| `scar_core_qw4_bank_ctrl_q_pre_f16` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator de `SCAR_QW4_SC_CTRL_Q_PRE_F16` em `bank_ctrl_flags` (`MSL 6p`) |
| `scar_core_qw4_so2_prep_rot_dim` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator mascarado `aux1 & ~BIT31` de `rot_dim` em `SCACHE_PREP_Q_SO2` protegendo ambos os ramos Q e K |
| `scar_core_qw4_so2_prep_qpre_f16` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator de `SCAR_QW4_SO2_PREP_QPRE_F16_BIT` em `SCACHE_PREP_Q_SO2` |
| `scar_core_qw4_sc_eff_pre_blk` | `native/include/ai/poc/scar_qw4_math.inc` | All | Tamanho adaptativo de bloco SCache (`32u` para `b_cap_eff ∈ [128,255]` sob `can_chunk`, senão `64u`) |
| `scar_core_qw4_q_pre_f16_bytes` | `native/include/ai/poc/scar_qw4_math.inc` | All | Footprint exato em bytes `t_cnt*n_q*(8 + 2*hd)` do payload `[q_meta \| q_f16]` em `d_work_e + o0_off` |
| `scar_core_qw4_bank_ctrl_biorth_fp16` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator `biorth_fp16` de `bank_ctrl_flags` (`MSL 6b/6p/6c/6c_chunk` + `CUDA`) |
| `scar_core_qw4_sc_pre_ctrl_chunk` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator `chunk_en` de `bank_ctrl_flags` (`MSL 6p/6a/6b`) |
| `scar_core_qw4_biorth_knorm_words` | `native/include/ai/poc/scar_qw4_math.inc` | All | Contagem de words `uint32` do buffer `sc_biorth_knorm` (+ `bkvexp` co-localizado sob `BIORTH_FP16`) |
| `scar_core_qw4_biorth_bkvexp_off` | `native/include/ai/poc/scar_qw4_math.inc` | All | Offset em words `uint32` de `bkvexp` co-localizado dentro de `sc_biorth_knorm` |
| `scar_core_qw4_work_sc_chunk_rec_floats` | `native/include/ai/poc/scar_qw4_math.inc` | All | Stride único `2*kv_out + 3*n_kv + 1` de registro chunk `6a -> 6b` incluindo `evict_step` |
| `scar_core_qw4_work_sc_chunk_off` | `native/include/ai/poc/scar_qw4_math.inc` | All | Offset único em floats do stash chunk `6a -> 6b` em `d_work_sc` (`MSL 6a/6b`) |
| `SCAR_QW4_USCAR_DRAIN_KAPPA_F32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Limiar cosseno seletivo `0.60f` para drain automático `Biorth -> .uscar v2` |
| `SCAR_QW4_USCAR_INJ_SCALE_F32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Escala de injeção `.uscar v2` (`0.5f`) compartilhada entre C99 e Metal (`k_qw4_elem_op` `mode==5u`) |
| `SCAR_QW4_USCAR_REMEMBER_KAPPA_F32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Limiar cosseno padrão (`0.25f`) de cartuchos Online RRR |
| `SCAR_QW4_USCAR_RIDGE_LAMBDA_F32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Regularização ridge padrão (`0.05f`) de cartuchos Online RRR |
| `SCAR_QW4_USCAR_MAX_OBS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto `64u` de observações Online RRR garantindo caminho Dual Thin-QR `< 3 ms` |
| `SCAR_QW4_USCAR_DEFAULT_RANK` | `native/include/ai/poc/scar_qw4_math.inc` | All | Posto padrão `8u` de cartuchos `.uscar v2` |
| `SCAR_QW4_SC_USCAR_BIT_QUERY` | `native/include/ai/poc/scar_qw4_math.inc` | All | Bit `1u` de `ScarGpuQw4ScacheParams.has_uscar` habilitando cálculo `qu_D` e linhas ortogonais per-KV/`V_rem` em `d_uscar_q` |
| `SCAR_QW4_SC_USCAR_BIT_DRAIN` | `native/include/ai/poc/scar_qw4_math.inc` | All | Bit `2u` de `ScarGpuQw4ScacheParams.has_uscar` habilitando gravação Zero-Sync de evicções Biorth |
| `SCAR_QW4_SC_USCAR_BIT_DISP_GATE` | `native/include/ai/poc/scar_qw4_math.inc` | All | Bit `4u` de `ScarGpuQw4ScacheParams.has_uscar` emitindo porta de dispersão `g_u(hq)` na cauda de `d_uscar_tmp` |
| `SCAR_QW4_USCAR_CLUSTER_MAX_OBS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto `16u` de observações por cluster esférico guloso em `scar_qw4_drain_biorth_ring_to_uscar` |
| `SCAR_QW4_USCAR_KAPPA_MIN_F32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Piso `0.35f` do horizonte esférico empírico adaptativo `kappa_c` em `scar_core_qw4_uscar_adaptive_kappa_f32` |
| `SCAR_QW4_USCAR_KAPPA_MAX_F32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto `0.65f` do horizonte esférico empírico adaptativo `kappa_c` em `scar_core_qw4_uscar_adaptive_kappa_f32` |
| `SCAR_QW4_USCAR_KAPPA_SINGLETON_F32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Horizonte `0.50f` para cluster singleton (`count <= 1`) em `scar_core_qw4_uscar_adaptive_kappa_f32` e `Gate 53a` |
| `scar_core_qw4_uscar_disp_gate_f32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Porta de dispersão não-condicionada `0.5*(1 - clamp(p_ns_32,0,1))^2` para `Slice(hkv)` (C99/Metal/CUDA) |
| `scar_core_qw4_uscar_adaptive_kappa_f32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Horizonte empírico adaptativo `kappa_c = clamp(c_min - 0.08, 0.35, 0.65)` (singleton `0.50f`) |
| `SCAR_QW4_RRR_DRAIN_RING_CAP` | `native/include/ai/poc/scar_qw4_math.inc` | All | Capacidade saturante por cabeça KV (`256u`) do anel de drain `Biorth -> .uscar v2` |
| `SCAR_QW4_RRR_DRAIN_MIN_BATCH` | `native/include/ai/poc/scar_qw4_math.inc` | All | Lote mínimo padrão (`8u`) para disparo de drain Online RRR |
| `SCAR_QW4_RRR_DRAIN_RING_HASHES` | `native/include/ai/poc/scar_qw4_math.inc` | All | Número de hashes rotativos (`64u`) do anel de drain automático |
| `SCAR_QW4_RRR_DRAIN_HASH_BASE` | `native/include/ai/poc/scar_qw4_math.inc` | All | Base reservada `0x5252524452414940ULL` de cartuchos auto-RRR |
| `SCAR_QW4_RRR_DRAIN_HASH_MASK` | `native/include/ai/poc/scar_qw4_math.inc` | All | Máscara `0xFFFFFFFFFFFFFFC0ULL` (`[BASE..BASE+63]`) de proteção do namespace reservado auto-RRR |
| `SCAR_QW4_RRR_DRAIN_WINDOW_OBS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Tamanho de janela temporal coerente `16u` obs para cartuchos rank-8 |
| `SCAR_QW4_RRR_DRAIN_MAX_WINDOWS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto `8u` janelas temporais por chamada de drain |
| `SCAR_QW4_AUTO_RRR_PREFILL_STRIDE` | `native/include/ai/poc/scar_qw4_math.inc` | All | Passo canônico `2048u` tokens de drain `--auto-rrr` entre chunks de prefill |
| `scar_core_qw4_uscar_anchor_sc_ord` | `native/include/ai/poc/scar_qw4_math.inc` | All | Camada âncora canônica a `3/4` de profundidade (`(3*(N-1))/4`) |
| `SCAR_QW4_USCAR_REMEMBER_MAX_TOKENS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto `1024u` de tokens em `remember_tokens` |
| `scar_core_qw4_rrr_drain_rec_floats` | `native/include/ai/poc/scar_qw4_math.inc` | All | Stride único `2*hd + 2` de registro do anel drain Biorth |
| `scar_core_qw4_uscar_cap_row_floats` | `native/include/ai/poc/scar_qw4_math.inc` | All | Stride único `2*D + 4` de linha de captura Online RRR |
| `SCAR_QW4_SC_PRE_BLK` | `native/include/ai/poc/scar_qw4_math.inc` | All | Tamanho de bloco `64u` tokens do pré-cálculo GQA-8 SGM de scores SCache |
| `SCAR_QW4_SC_PRE_SGM_K_TILE` | `native/include/ai/poc/scar_qw4_math.inc` | All | Largura de tile `32u` chaves de `k_qw4_scache_score_precomp` GQA-8 SGM |
| `SCAR_QW4_SC_RECALL_FAST_CANDS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Capacidade SRAM `64u` do tile de compactação de candidatos e acumulação V em `k_qw4_scache_mh_recall` |
| `scar_core_qw4_pack_sc_pre_ctrl` | `native/include/ai/poc/scar_qw4_math.inc` | All | Empacotador `(pre_en, sub_b_or_tblk)` nos bits `[16..23]` de `bank_ctrl_flags` |
| `scar_core_qw4_sc_pre_ctrl_en` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator `pre_en` dos bits superiores de `bank_ctrl_flags` (`MSL 6a/6b/6c`) |
| `scar_core_qw4_sc_pre_ctrl_sub_b` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator `sub_b`/`t_blk` de `bank_ctrl_flags` (`MSL precomp/6c`) |
| `scar_core_qw4_sc_dirty_ring_words` | `native/include/ai/poc/scar_qw4_math.inc` | All | Contagem de words `uint32` do bitset dirty de slots físicos Ring |
| `scar_core_qw4_sc_dirty_biorth_words` | `native/include/ai/poc/scar_qw4_math.inc` | All | Contagem de words `uint32` por cabeça KV do bitset dirty Biorth |
| `scar_core_qw4_sc_dirty_log_words` | `native/include/ai/poc/scar_qw4_math.inc` | All | Tamanho total em words `uint32` do bitset dirty `Ring + n_kv*Biorth` |
| `scar_core_qw4_dn_v_tile` | `native/include/ai/poc/scar_qw4_math.inc` | All | Geometria única `V_TILE` (`8/4/vd`) de `k_qw4_deltanet_recur_batch` |
| `scar_core_qw4_chunk_meta_pack_u32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Empacotador único de metadado `valid|bucket` de handoff `6a -> 6b` em `chunk_stash` (`MSL 6a`) |
| `scar_core_qw4_chunk_meta_valid` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator único de bit `valid` de metadado `chunk_stash` (`MSL 6b`) |
| `scar_core_qw4_chunk_meta_bucket` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator único de índice de bucket `[0..127]` de metadado `chunk_stash` (`MSL 6b`) |
| `SCAR_QW4_SC_META_HDR_LEN` | `native/include/ai/poc/scar_qw4_math.inc` | All | Cabeçalho fixo `8u` `uint32` do buffer GPU `d_sc_meta` |
| `SCAR_QW4_SC_META_PER_KV` | `native/include/ai/poc/scar_qw4_math.inc` | All | Stride `2u` `uint32` por `(hkv, bk)` em `d_sc_meta` (`bcnt` + `surp_ema`, zero palavras mortas) |
| `SCAR_QW4_SC_META_INNOV_IDX` | `native/include/ai/poc/scar_qw4_math.inc` | All | Índice `3u` de `scache_innovation` em `d_sc_meta` |
| `scar_core_qw4_sc_meta_len` | `native/include/ai/poc/scar_qw4_math.inc` | All | Tamanho `8 + 2 * n_kv` do buffer `d_sc_meta` |
| `SCAR_QW4_SC_META_BIORTH_EVICT_IDX` | `native/include/ai/poc/scar_qw4_math.inc` | All | Índice de cabeçalho `5u` de `d_sc_meta` sinalizando `evict_flag` entre 6a e 6b |
| `SCAR_QW4_SC_META_KV_BCNT_OFF` | `native/include/ai/poc/scar_qw4_math.inc` | All | Offset `0u` de `bcnt` no bloco por cabeça KV de `d_sc_meta` |
| `SCAR_QW4_SC_META_KV_SEMA_OFF` | `native/include/ai/poc/scar_qw4_math.inc` | All | Offset `1u` de `surp_ema` (bits f32) no bloco por cabeça KV de `d_sc_meta` |
| `scar_core_qw4_ring_age_u32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Idade circular exata de slot no `SlidingRing` |
| `SCAR_QW4_MAX_RING_BANKS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Teto canônico `8u` de bancos `ScarRingBank` disjuntos |
| `SCAR_QW4_BANK_EPHEMERAL` | `native/include/ai/poc/scar_qw4_math.inc` | All | Flag `0x01u` de banco efêmero (`0 B` em `SCARQW4S v2`, proíbe `PROMOTE`) |
| `SCAR_QW4_BANK_PROMOTE` | `native/include/ai/poc/scar_qw4_math.inc` | All | Flag `0x02u` habilitando promoção de evicção do banco para `W_fast`/`Biorth`/`.uscar` |
| `SCAR_QW4_BANK_ACTIVE_MASK` | `native/include/ai/poc/scar_qw4_math.inc` | All | Máscara `EPHEMERAL \| PROMOTE \| ELASTIC \| SUPERSEDE \| FREEZE_ONCE` de políticas ativas fail-closed |
| `SCAR_QW4_BANK_ELASTIC` | `native/include/ai/poc/scar_qw4_math.inc` | All | Flag `0x04u` de evicção elástica 2-Zonas em Bank 0 e `EPHEMERAL` ThinkRing (`cap >= 16`) |
| `SCAR_QW4_ELASTIC_MIN_CAP` | `native/include/ai/poc/scar_qw4_math.inc` | All | Capacidade mínima `16u` de Bank 0 e `EPHEMERAL` ThinkRing para modo elástico 2-Zonas |
| `SCAR_QW4_SC_CTRL_RING_ELASTIC` | `native/include/ai/poc/scar_qw4_math.inc` | All | Bit `0x04u` de `bank_ctrl_flags` sinalizando 2-Zonas elástico (Bank 0 / `EPHEMERAL` ThinkRing) |
| `scar_core_qw4_bank_ctrl_elastic` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator `ring_elastic` de `bank_ctrl_flags` |
| `scar_core_qw4_ring_aux_has_birth` | `native/include/ai/poc/scar_qw4_math.inc` | All | Predicado único `(nb >= 2 \|\| is_elastic)` de alocação/leitura de `ring_birth` |
| `scar_core_qw4_elastic_tail_len` | `native/include/ai/poc/scar_qw4_math.inc` | All | Cauda FIFO protegida exata `(cap >= 16) ? (cap >> 2) : 0u` do modo elástico 2-Zonas |
| `SCAR_QW4_REACTIVE_MAX_PERIOD` | `native/include/ai/poc/scar_qw4_math.inc` | All | Período máximo `16u` de detecção de ciclo reativo |
| `SCAR_QW4_REACTIVE_DEFAULT_PEN_F32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Penalidade padrão `0.35f` do anti-loop reativo quando `anti_loop_pen == 0` |
| `scar_core_qw4_pack_samp_cycle_meta` | `native/include/ai/poc/scar_qw4_math.inc` | All | Empacotador `(rpos, cyc_period)` em `ScarGpuQw4SampleParams.cycle_meta` |
| `scar_core_qw4_samp_cycle_rpos` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator `rpos` de `ScarGpuQw4SampleParams.cycle_meta` |
| `scar_core_qw4_samp_cycle_period` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator `cyc_period` de `ScarGpuQw4SampleParams.cycle_meta` |
| `scar_core_qw4_recent_chron_idx` | `native/include/ai/poc/scar_qw4_math.inc` | All | Índice cronológico `0..rlen-1` no anel circular `recent_tokens` |
| `SCAR_QW4_BANK_SUPERSEDE` | `native/include/ai/poc/scar_qw4_math.inc` | All | Flag `0x08u` de `ArtifactRing` com compactação cronológica sem buracos por `ring_tag` |
| `SCAR_QW4_BANK_FREEZE_ONCE` | `native/include/ai/poc/scar_qw4_math.inc` | All | Flag `0x10u` de `GoalPin` write-once com transbordo transparente para Bank 0 |
| `SCAR_QW4_ROUTE_BANK_MASK` | `native/include/ai/poc/scar_qw4_math.inc` | All | Máscara `0x07u` de banco em `route_ids[]` |
| `SCAR_QW4_ROUTE_SUPERSEDE_BEFORE` | `native/include/ai/poc/scar_qw4_math.inc` | All | Bit `0x40u` de fronteira supersede-before-write em `route_ids[]` |
| `SCAR_QW4_ROUTE_CLEAR_BEFORE` | `native/include/ai/poc/scar_qw4_math.inc` | All | Bit `0x80u` de fronteira clear-before-write (`DiagRing`) em `route_ids[]` |
| `SCAR_QW4_SC_CTRL_RING_FP16` | `native/include/ai/poc/scar_qw4_math.inc` | All | Bit `0x01u` de `bank_ctrl_flags` habilitando `Ring K/V FP16` |
| `SCAR_QW4_SC_CTRL_HAS_RING_TAG` | `native/include/ai/poc/scar_qw4_math.inc` | All | Bit `0x02u` de `bank_ctrl_flags` sinalizando `ring_tag` em `ring_aux` |
| `SCAR_QW4_SC_CTRL_CLEAR_SHIFT` | `native/include/ai/poc/scar_qw4_math.inc` | All | Shift `8u` da máscara `clear_mask` em `bank_ctrl_flags` |
| `scar_core_qw4_pack_bank_ctrl` | `native/include/ai/poc/scar_qw4_math.inc` | All | Empacotador `(ring_fp16, has_tag, ring_elastic, clear_mask)` -> `ScarGpuQw4ScacheParams.bank_ctrl_flags` |
| `scar_core_qw4_bank_ctrl_ring_fp16` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator `ring_fp16` de `bank_ctrl_flags` |
| `scar_core_qw4_bank_ctrl_has_tag` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator `has_tag` de `bank_ctrl_flags` |
| `scar_core_qw4_bank_ctrl_clear_mask` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator `clear_mask` de `bank_ctrl_flags` |
| `scar_core_qw4_ring_aux_birth_off` | `native/include/ai/poc/scar_qw4_math.inc` | All | Offset único de `ring_birth` dentro de `ring_aux` |
| `scar_core_qw4_ring_aux_tag_off` | `native/include/ai/poc/scar_qw4_math.inc` | All | Offset único de `ring_tag` dentro de `ring_aux` |
| `scar_core_qw4_ring_aux_kvexp_off` | `native/include/ai/poc/scar_qw4_math.inc` | All | Offset único de `ring_kv_exp` dentro de `ring_aux` |
| `scar_core_qw4_ring_aux_rows` | `native/include/ai/poc/scar_qw4_math.inc` | All | Total de linhas `uint32[ring_len]` co-locadas em `ring_aux` |
| `SCAR_QW4_DEFAULT_CLI_RING_LEN` | `native/include/ai/poc/scar_qw4_math.inc` | All | Padrão CLI `512u` preservando `K=1` `0.0-ULP` com `MAX=2048u` |
| `SCAR_QW4_SC_META_EVICT_STEP_IDX` | `native/include/ai/poc/scar_qw4_math.inc` | All | Índice `6u` de `d_sc_meta` repassando `evict_step = ring_birth[gslot]` de `6a` para `6b` |
| `SCAR_QW4_SC_META_EVICT_BANK_IDX` | `native/include/ai/poc/scar_qw4_math.inc` | All | Índice `7u` de `d_sc_meta` registrando o banco evictado |
| `SCAR_QW4_SC_META_BANK_WORDS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Stride `4u` `uint32` por `ScarRingBank` em `d_sc_meta` e `sc_bank_state` |
| `SCAR_QW4_SC_META_BANK_RPOS_OFF` | `native/include/ai/poc/scar_qw4_math.inc` | All | Offset `0u` de `rpos` por banco em `d_sc_meta`/`sc_bank_state` |
| `SCAR_QW4_SC_META_BANK_RVAL_OFF` | `native/include/ai/poc/scar_qw4_math.inc` | All | Offset `1u` de `rval` por banco em `d_sc_meta`/`sc_bank_state` |
| `SCAR_QW4_SC_META_BANK_WC_OFF` | `native/include/ai/poc/scar_qw4_math.inc` | All | Offset `2u` de `write_count` por banco em `d_sc_meta`/`sc_bank_state` |
| `SCAR_QW4_SC_META_BANK_FLAGS_OFF` | `native/include/ai/poc/scar_qw4_math.inc` | All | Offset `3u` de flags/pad por banco em `d_sc_meta`/`sc_bank_state` |
| `SCAR_QW4_SC_META_BSPEC_OFFSET_OFF` | `native/include/ai/poc/scar_qw4_math.inc` | All | Offset `0u` de `offset` no espelho `bank_spec` de `d_sc_meta` |
| `SCAR_QW4_SC_META_BSPEC_CAP_OFF` | `native/include/ai/poc/scar_qw4_math.inc` | All | Offset `1u` de `cap` no espelho `bank_spec` de `d_sc_meta` |
| `SCAR_QW4_SC_META_BSPEC_POL_OFF` | `native/include/ai/poc/scar_qw4_math.inc` | All | Offset `2u` de `policy_flags` no espelho `bank_spec` de `d_sc_meta` |
| `scar_core_qw4_sc_meta_kv_off` | `native/include/ai/poc/scar_qw4_math.inc` | All | Offset unificado `(hkv, bkt, num_buckets)` em `d_sc_meta` |
| `scar_core_qw4_sc_meta_bank_state_off` | `native/include/ai/poc/scar_qw4_math.inc` | All | Offset unificado `bank_state[b]` em `d_sc_meta` |
| `scar_core_qw4_sc_meta_bank_spec_off` | `native/include/ai/poc/scar_qw4_math.inc` | All | Offset unificado `bank_spec[b]` em `d_sc_meta` |
| `scar_core_qw4_sc_meta_len_ex` | `native/include/ai/poc/scar_qw4_math.inc` | All | Tamanho estendido `d_sc_meta` suportando `K` bancos e `K_b` baldes Biorth |
| `scar_core_qw4_pack_bank_cfg` | `native/include/ai/poc/scar_qw4_math.inc` | All | Empacotador bit-a-bit `(num_banks, write_bank, read_mask, biorth_buckets)` em `ScarGpuQw4ScacheParams.bank_cfg` |
| `scar_core_qw4_bank_cfg_num_banks` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator de `num_banks >= 1` de `bank_cfg` |
| `scar_core_qw4_bank_cfg_write_bank` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator de `write_bank` de `bank_cfg` |
| `scar_core_qw4_bank_cfg_read_mask` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator de `read_mask` (`0 -> 0xFF`) de `bank_cfg` |
| `scar_core_qw4_bank_cfg_biorth_buckets` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator de `biorth_buckets >= 1` de `bank_cfg` |
| `scar_core_qw4_ring_birth_age_u32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Idade global exata via `ring_birth[gslot]` para bancos não-consecutivos |
| `scar_core_qw4_codec_enabled` | `native/include/ai/poc/scar_qw4_math.inc` | All | Predicado único `v1/v2/v3` de codec PoC (`V1=0`: `{1,2,5,6,7,9}`; `V1=1`: `{0..9}`) |
| `SCAR_QW4_HIT_BUF_WORDS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Tamanho `8u` words (`32B`) do buffer `d_uscar_hits` |
| `SCAR_QW4_HIT_BUF_STRIDE` | `native/include/ai/poc/scar_qw4_math.inc` | All | Stride `4u` words (`16B`) entre passo final e acumulador prefill em `d_uscar_hits` |
| `SCAR_QW4_HIT_BUF_USCAR_OFF` | `native/include/ai/poc/scar_qw4_math.inc` | All | Offset `0u` de hits `.uscar v2` em `d_uscar_hits` |
| `scar_core_qw4_uscar_q_fold` | `native/include/ai/poc/scar_qw4_math.inc` | All | Fator floor `>= 1u` de dobra GQA `o_in / d_model` sem OOB `o_in < d_model` para consulta/captura `.uscar v2` |
| `scar_core_qw4_uscar_per_kv_enabled` | `native/include/ai/poc/scar_qw4_math.inc` | All | Predicado único de subespaços ortogonais por cabeça KV (`n_kv == 1 && hd <= D`, ou `n_kv * hd + 32 <= D`) para `.uscar v2` |
| `scar_core_qw4_uscar_rem_dim` | `native/include/ai/poc/scar_qw4_math.inc` | All | Largura `d_model - n_kv * hd` (`>= 32u`, senão `0u`) do subespaço ortogonal `V_rem` de `remember_tokens` |
| `scar_core_qw4_uscar_query_rows` | `native/include/ai/poc/scar_qw4_math.inc` | All | Contagem canônica de linhas de consulta `.uscar v2` (`n_q + (rem_dim > 0)`, ou `1u` legado) |
| `SCAR_QW4_SCACHE_FINISH_USCAR_NONE` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `0u` de `ep.aux0` em `SCACHE_FINISH` (sem injeção `.uscar v2`) |
| `SCAR_QW4_SCACHE_FINISH_USCAR_LEGACY` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `1u` de `ep.aux0` em `SCACHE_FINISH` (injeção legada single-token `b == 0` via `buf_b[idx % D]`) |
| `SCAR_QW4_SCACHE_FINISH_USCAR_PER_KV` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `2u` de `ep.aux0` em `SCACHE_FINISH` (injeção ortogonal `Slice(hkv)`) |
| `SCAR_QW4_SCACHE_FINISH_USCAR_PER_KV_REM` | `native/include/ai/poc/scar_qw4_math.inc` | All | Modo `3u` de `ep.aux0` em `SCACHE_FINISH` (injeção `Slice(hkv)` + `V_rem` linha `n_q`) |
| `scar_core_qw4_uscar_finish_aux0` | `native/include/ai/poc/scar_qw4_math.inc` | All | Resolvedor único de `SCAR_QW4_SCACHE_FINISH_USCAR_*` a partir de `(want_uscar, n_kv, hd, d_model)` |
| `scar_core_qw4_uscar_pack_geom_u32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Empacotador `20+12` bits `(hi, hd)` para `SCACHE_FINISH` e `USCAR_CAP_OBS` (zero overflow `gqa_rep == 65536`) |
| `scar_core_qw4_uscar_unpack_hi_u32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator 20-bit superior (`gqa_rep`/`n_kv`) de `scar_core_qw4_uscar_pack_geom_u32` |
| `scar_core_qw4_uscar_unpack_hd_u32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator 12-bit inferior (`hd <= 4095`) de `scar_core_qw4_uscar_pack_geom_u32` |
| `scar_core_qw4_fold_mean_2e_f32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Média dobrada `2^E` FTZ-imune em `q_fold` tiles de passo `D` para consulta/captura `.uscar v2` |
| `scar_core_qw4_fold_mean_rem_2e_f32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Média dobrada $2^E$ com contagem exata por coordenada em `V_rem` quando `o_in % rem_dim != 0` (`4096 % 1536`) |
| `scar_core_qw4_uscar_fold_coord_2e_f32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Dobra única por coordenada `.uscar v2` cobrindo os 3 regimes (`!per_kv`, `V_rem`, `MQA`) com guarda de limites (C99, Metal, CUDA) |
| `scar_core_qw4_uscar_finish_inj_f32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator 6-arg único de injeção escalada `.uscar v2` em `SCACHE_FINISH` (`LEGACY`/`PER_KV`/`PER_KV_REM`, lê cauda `g_u(hq)` em `buf_b[q_rows*D+hq]` para `Slice(hkv)`, mantém `V_rem` e `LEGACY` sem porta em `0.5f`, fail-closed) |
| `SCAR_QW4_DEFAULT_CLI_MULTI_BANK_RING_LEN` | `native/include/ai/poc/scar_qw4_math.inc` | All | Comprimento aditivo CLI `1280u` para perfis multi-banco (`think`/`agent`/`agent-pro`) preservando `512u` no modo `single` |
| `SCAR_QW4_SPEC_MAX_4G_HOPS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Limite `4u` de saltos na cadeia reversa `prev4[32768]` de colisões 4-grama em `ScarQw4TokenDrafter` |
| `SCAR_QW4_SPEC_LOW_M8_THRESH_F32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Limiar calibrado `1.50f` na escala bruta de `cap_margin_m8` para estrangulamento especulativo `<= 4` |
| `SCAR_QW4_RING_ATTN_RAMP_MIN_AGE` | `native/include/ai/poc/scar_qw4_math.inc` | All | Idade mínima `4u` da rampa inteira pura `[4..16]` de acumulação Q15 no anel `SCache` |
| `SCAR_QW4_RING_NB_RADIUS` | `native/include/ai/poc/scar_qw4_math.inc` | All | Raio `8u` de lookahead de vizinhos do anel em Q15 (`+1..+8` FIFO; `+-1..+-8` filtrado por birth futuro) |
| `SCAR_QW4_RING_NB_MAX_BIRTH_DIFF` | `native/include/ai/poc/scar_qw4_math.inc` | All | Delta máximo `12u` de `birth_step` futuro no lookahead de vizinhos do anel (`birth_opt != NULL`) |
| `scar_core_qw4_ring_age_scale_q15_u32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Escalador inteiro puro `0-ULP` da rampa Q15 de idade `[4..16]` (`C99 == Metal == CUDA`) |
| `scar_core_qw4_ring_nb_merge_q15_u32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Fusão `max(q_self, max_nb >> 1)` em Q15 bruto antes de `attn_sat_sal` (`C99 == Metal == CUDA`) |
| `scar_core_qw4_ring_future_within_u32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Predicado unsigned sem overflow `1 <= b_cand - b_evict <= max_diff` para vizinhos futuros do anel |
| `scar_core_qw4_ring_nb_max_q15_u32` | `native/include/ai/poc/scar_qw4_math.inc` | All | Varredor único de vizinhos do anel em Q15 (`+1..+8` FIFO; `+-1..+-8` filtrado por birth futuro `1..12`; `C99 == Metal == CUDA`) |
| `scar_core_qw4_bank_should_elastic_evict` | `native/include/ai/poc/scar_qw4_math.inc` | All | Predicado único de despejo elástico por banco (`Bank 0` após `sink_cnt >= sink_len`; `EPHEMERAL` `b > 0` imediato) |
| `SCAR_QW4_REACTIVE_MAX_PEN_F32` | `native/include/ai/poc/scar_qw4_math.inc` | `C11/C++20/CUDA/MSL` | Teto `8.0f` de penalidade reativa de repetição |
| `SCAR_QW4_DEFAULT_CLI_BIORTH_SLOTS` | `native/include/ai/poc/scar_qw4_math.inc` | `C11/Tools` | Padrão CLI `1024u` (`kb=2×512`, `32K+` `O(1)` Wave L3) |
| `SCAR_QW4_DEFAULT_CLI_SAL_DECAY_F32` | `native/include/ai/poc/scar_qw4_math.inc` | `C11/Tools` | Padrão CLI `0.99995f` (`τ=20K`, `32K+` `O(1)` Wave L3) |
| `SCAR_QW4_SC_META_BSPEC_EL_FLOOR_OFF` | `native/include/ai/poc/scar_qw4_math.inc` | All | Offset `3u` (`pad0` efêmero em `bank_spec` de `d_sc_meta`, `0` ABI) do hint auto-certificável $O(1)$ de piso elástico |
| `SCAR_QW4_SC_CTRL_DEFER_WFAST` | `native/include/ai/poc/scar_qw4_math.inc` | All | Bit `0x08000000u` (bit 27) de `bank_ctrl_flags` deferindo `W_fast` chunk para Multi-TG `6a-2 -> 6a-3` |
| `SCAR_QW4_WFAST_ROWS_PER_TG` | `native/include/ai/poc/scar_qw4_math.inc` | All | `8u` linhas `W_fast` por TG (`8 × 16-lane` half-warps, `tg_size=128`) em `k_qw4_scache_wfast_chunk_rows` |
| `scar_core_qw4_bank_ctrl_defer_wfast` | `native/include/ai/poc/scar_qw4_math.inc` | All | Extrator `SCAR_QW4_SC_CTRL_DEFER_WFAST` de `bank_ctrl_flags` |
| `scar_core_qw4_wfast_kv_stride` | `native/include/ai/poc/scar_qw4_math.inc` | All | Stride alinhado a 16B `(kv_out + 3) & ~3` (overflow-safe) para linhas `wfast_ku`/`wfast_pred` em `d_work_sc` |
| `scar_core_qw4_work_sc_wfast_ku_off` | `native/include/ai/poc/scar_qw4_math.inc` | All | Offset float 16B-alinhado de `wfast_ku` na cauda de `d_work_sc` após `chunk_stash` |
| `scar_core_qw4_work_sc_wfast_pred_off` | `native/include/ai/poc/scar_qw4_math.inc` | All | Offset float 16B-alinhado de `wfast_pred` na cauda de `d_work_sc` |
| `scar_core_qw4_work_sc_wfast_flags_off` | `native/include/ai/poc/scar_qw4_math.inc` | All | Offset uint32 de `wfast_flags[SCAR_QW4_SC_PRE_BLK]` na cauda de `d_work_sc` |
| `scar_core_qw4_can_defer_chunk_wfast` | `native/include/ai/poc/scar_qw4_math.inc` | All | Predicado único fail-closed de elegibilidade Multi-TG `W_fast` (`t_cnt >= 4`, `4 <= sub_d <= 256`, `sub_d % 4 == 0`, geometria exata) |

### Estado 2 — Uso Único em Header/Shader Compartilhado (`<= 1` consumidor ativo)

| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `SCAR_QW4_RING_FP16_EXP_SHIFT` | `native/include/ai/poc/scar_qw4_math.inc` | Shift `13` interno a `scar_core_qw4_ring_fp16_exp_from_amax_u32` |
| `SCAR_QW4_RING_FP16_NORM_MAX_U16` | `native/include/ai/poc/scar_qw4_math.inc` | Teto normalizado `0x7000u` interno a `scar_core_qw4_ring_fp16_max_abs_u16` |
| `SCAR_QW4_BIORTH_SPAN_MOM_F32` | `native/include/ai/poc/scar_qw4_math.inc` | Momento causal FIR `0.65f` calibrado para horizonte longo, `1×` em `scar_core_qw4_biorth_sal_ema_f32` |
| `SCAR_QW4_MAX_CHUNK_JOINT_SLOTS` | `native/include/ai/poc/scar_qw4_math.inc` | `10312u` = `SCAR_QW4_MAX_JOINT_SLOTS + 64u`, `1×` em `k_qw4_scache_mh_recall_chunk` |
| `SCAR_QW4_SC_CTRL_HAS_Q_GATE` | `native/include/ai/poc/scar_qw4_math.inc` | Bit `0x10u` de `bank_ctrl_flags` para `q_stride` em `6c_chunk` |
| `scar_core_qw4_bank_ctrl_has_q_gate` | `native/include/ai/poc/scar_qw4_math.inc` | Extrator `has_q_gate` de `bank_ctrl_flags`, `1×` em `k_qw4_scache_mh_recall_chunk` |
| `SCAR_QW4_BIORTH_AGE_SPAN_F32` | `native/include/ai/poc/scar_qw4_math.inc` | `1.0f - SCAR_QW4_BIORTH_AGE_FLOOR_F32 = 0.15f`, `1×` em `scar_core_qw4_biorth_age_factor_f32` |
| `SCAR_QW4_BIORTH_MUT_MIN_NOPE_DIM` | `native/include/ai/poc/scar_qw4_math.inc` | `32u`, `1×` em `scar_core_qw4_biorth_nope_enabled` |
| `SCAR_QW4_WFAST_UNIFORM_TAU_F32` | `native/include/ai/poc/scar_qw4_math.inc` | `8192.0f` ($2^{13}$), `1×` em `scar_core_qw4_wfast_alpha_uniform_f32` |
| `SCAR_QW4_BIORTH_MUT_SAL_MARGIN_F32` | `native/include/ai/poc/scar_qw4_math.inc` | `0.75f` de margem de supersede pós-frase (`>12` tokens), `1×` em `scar_core_qw4_biorth_supersede_eligible_ex_f32` |
| `SCAR_QW4_RRR_DRAIN_REC_META_FLOATS` | `native/include/ai/poc/scar_qw4_math.inc` | `2u`, `1×` em `scar_core_qw4_rrr_drain_rec_floats` |
| `SCAR_QW4_USCAR_CAP_ROW_PAD_FLOATS` | `native/include/ai/poc/scar_qw4_math.inc` | `4u`, `1×` em `scar_core_qw4_uscar_cap_row_floats` |
| `SCAR_QW4_USCAR_DRAIN_GAIN_F32` | `native/include/ai/poc/scar_qw4_math.inc` | `0.20f`, `1×` em `scar_qw4_drain_biorth_ring_to_uscar` |
| `SCAR_QW4_SC_CTRL_PRE_EN_BIT` | `native/include/ai/poc/scar_qw4_math.inc` | Bit `0x00010000u` de `bank_ctrl_flags` para `pre_en` |
| `SCAR_QW4_SC_CTRL_PRE_SUB_SHIFT` | `native/include/ai/poc/scar_qw4_math.inc` | Shift `17u` de `sub_b`/`t_blk` em `bank_ctrl_flags` |
| `SCAR_QW4_SC_CTRL_PRE_SUB_MASK` | `native/include/ai/poc/scar_qw4_math.inc` | Máscara 7-bit `0x7Fu` de `sub_b`/`t_blk` em `[0..127]` em `bank_ctrl_flags` |
| `SCAR_QW4_ROUTE_KNOWN_MASK` | `native/include/ai/poc/scar_qw4_math.inc` | Máscara `0xC7u` de bits válidos em `route_ids[]`, `1×` em `scar_qw4_validate_route_step` |
| `SCAR_QW4_WFAST_DEFER_MIN_BATCH` | `native/include/ai/poc/scar_qw4_math.inc` | Lote mínimo `4u` para deferimento Multi-TG `W_fast`, `1×` em `scar_core_qw4_can_defer_chunk_wfast` |
| `SCAR_QW4_USCAR_TARGET_GAIN_F32` | `native/include/ai/poc/scar_qw4_math.inc` | Teto trust-region RMS (`0.25f`), `1×` em `scar_qw4_uscar_mint_from_cap_rows` (unificado C99+Metal+CUDA) |
| `SCAR_QW4_USCAR_CLUSTER_COS_F32` | `native/include/ai/poc/scar_qw4_math.inc` | Limiar `0.55f` de clusterização esférica gulosa, `1×` em `scar_qw4_drain_biorth_ring_to_uscar` |
| `SCAR_QW4_USCAR_KAPPA_MARGIN_F32` | `native/include/ai/poc/scar_qw4_math.inc` | Margem `0.08f` de `kappa_c = c_min - 0.08f`, `1×` em `scar_core_qw4_uscar_adaptive_kappa_f32` |

### Estado 3 — Dívida DRY Aberta

- **0 itens.**
