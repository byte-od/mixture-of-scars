# Categoria C2 — `SCache MH` BiorthogonalDualWheel, `knorm`, `ScarRingBank` & `MasterCtrlRing`

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `C2`** · **`238` Estado 1 + `25` Estado 2 = `263` símbolos (`0` Estado 3)**

## Categoria C2 — `SCache MH` BiorthogonalDualWheel, `knorm`, `ScarRingBank` & `MasterCtrlRing`

### Estado 1 — Canônico Compartilhado (Reuso Obrigatório, Zero Bypass)
| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `scar_core_so2_inv_freq_base_f32` | `native/include/scar_math_2e_core.inc` | All | Frequência inversa planar `SO(2)` parametrizada em `base_freq` |
| `scar_core_qw4_so2_eff_dim` | `native/include/scar_math_2e_core.inc` | All | Dimensão efetiva par `min(cfg_so2_dim, head_dim) & ~1u` de fase planar `SO(2)` em `SCache MH` |
| `SCAR_QW4_SO2_BASE_FREQ_F32` | `native/include/scar_math_2e_core.inc` | All | Base de frequência `1.0e7f` padrão Qwen4 `SO(2)` |
| `SCAR_QW4_SCACHE_RING_BETA_F32` | `native/include/scar_math_2e_core.inc` | All | Escala de curvatura `0.5f` do `SlidingRing` `Tsallis-1.5` |
| `SCAR_QW4_SCACHE_RING_BETA_MAX_F32` | `native/include/scar_math_2e_core.inc` | All | Teto fail-closed `4.0f` de `scache_ring_beta` |
| `SCAR_QW4_BIORTH_DEDUP_COS_F32` | `native/include/scar_math_2e_core.inc` | All | Limiar `0.985f` de deduplicação não-corruptiva per-head no `BiorthogonalDualWheel` |
| `SCAR_QW4_BIORTH_DEDUP_VCOS_F32` | `native/include/scar_math_2e_core.inc` | All | Limiar cosseno de valor `0.95f` para dedup guardado por valor no Biorth |
| `SCAR_QW4_MIN_BIORTH_SLOTS` | `native/include/scar_math_2e_core.inc` | All | Piso canônico `4u` de slots da roda dupla biortogonal Qw4 |
| `SCAR_QW4_MAX_SINK_LEN` | `native/include/scar_math_2e_core.inc` | All | Teto canônico `8u` de attention sinks fixados |
| `SCAR_QW4_MAX_JOINT_SLOTS` | `native/include/scar_math_2e_core.inc` | All | Teto `10248u` (`2048+8+8192`) do simplex conjunto competitivo `Tsallis-1.5` |
| `SCAR_QW4_MAX_BIORTH_TOTAL_SLOTS` | `native/include/scar_math_2e_core.inc` | All | Teto total `8192u` de slots Biorth agregados entre `<= 128` baldes |
| `SCAR_QW4_MAX_BIORTH_BUCKET_SLOTS` | `native/include/scar_math_2e_core.inc` | All | Teto `256u` por balde Biorth mantendo `6b <= 8 KiB` |
| `SCAR_QW4_MAX_BIORTH_BUCKETS` | `native/include/scar_math_2e_core.inc` | All | Teto `128u` baldes ortogonais Walsh–Rademacher `H_8` completos |
| `SCAR_QW4_BIORTH_SAL_CAP_F32` | `native/include/scar_math_2e_core.inc` | All | Teto `1.50f` de saliência estrutural `Biorth` |
| `SCAR_QW4_BIORTH_RECALL_BOOST_F32` | `native/include/scar_math_2e_core.inc` | All | Reforço suave `0.01f` em hit de recall `Biorth` |
| `SCAR_QW4_BIORTH_RECALL_CAP_F32` | `native/include/scar_math_2e_core.inc` | All | Teto anti-freeze `1.40f` de reforço por recall |
| `SCAR_QW4_BIORTH_AGE_FLOOR_F32` | `native/include/scar_math_2e_core.inc` | All | Piso não-apodrecente `0.85f` do fator racional de idade |
| `scar_core_qw4_biorth_recall_boost_f32` | `native/include/scar_math_2e_core.inc` | All | Reforço Law-7 fail-closed de saliência em hit de recall `Biorth` |
| `SCAR_QW4_RING_ATTN_MIN_AGE` | `native/include/scar_math_2e_core.inc` | All | Idade de peso pleno `16u` da rampa inteira `[4..16]` de atenção `Q15` não-local no `SlidingRing` |
| `SCAR_QW4_Q15_BASE_SCALE_U32` | `native/include/scar_math_2e_core.inc` | All | Escala inteira base `32768u` (`Q15`) para acumulação determinística de atenção |
| `SCAR_QW4_STATE_MAX_ATTN_Q15` | `native/include/scar_math_2e_core.inc` | All | Teto saturante `1u << 30` de atenção Q15 anti-wrap |
| `scar_core_qw4_q15_unit_u32` | `native/include/scar_math_2e_core.inc` | All | Quantum inteiro `Q15` overflow-safe por razão `gqa_rep` |
| `scar_core_qw4_prob_to_q15_u32` | `native/include/scar_math_2e_core.inc` | All | Conversor determinístico `NaN`-safe `p -> Q15` |
| `scar_core_qw4_q15_sat_add_u32` | `native/include/scar_math_2e_core.inc` | All | Soma Q15 saturada overflow-free `<= 1u << 30`, comutativa/associativa |
| `scar_core_qw4_attn_sat_sal_f32` | `native/include/scar_math_2e_core.inc` | All | Saliência racional $C^1$ saturada pela atenção não-local `Q15` em `[0.80, 1.35]` |
| `scar_core_qw4_biorth_base_sal_f32` | `native/include/scar_math_2e_core.inc` | All | Saliência base geométrica combinando `s_attn` e surpresa WY `surp` |
| `scar_core_qw4_biorth_sal_ema_f32` | `native/include/scar_math_2e_core.inc` | All | EMA canônico de saliência `BiorthogonalDualWheel` |
| `scar_core_qw4_biorth_age_factor_f32` | `native/include/scar_math_2e_core.inc` | All | Fator de idade racional $C^1$ não-apodrecente em `(0.85, 1.00]` parametrizado por `sal_decay` |
| `scar_core_qw4_loo_uniqueness_f32` | `native/include/scar_math_2e_core.inc` | All | Unicidade ortogonal exata ridge Behrens–Scharf LOO `1 / sqrt((G+lambda I)^-1_mm)` em `[0, 1]` |
| `scar_core_qw4_biorth_cand_score_f32` | `native/include/scar_math_2e_core.inc` | All | Pontuador de admissão por energia ortogonal quadrática `r_perp^2 * s_eff` |
| `scar_core_qw4_biorth_slot_score_f32` | `native/include/scar_math_2e_core.inc` | All | Pontuador de evicção Behrens–Scharf `((u_loo * bsal) * u_loo) * age_f` FTZ/overflow-safe |
| `scar_core_qw4_wfast_disp_gate_f32` | `native/include/scar_math_2e_core.inc` | All | Portão de dispersão `Tsallis-1.5` sink-excluído `0.25 * (1 - p_ns_32 / p_ns^{3/2})^2` (zero `log()`, AGX-FTZ imune) |
| `SCAR_QW4_WFAST_DISP_GAIN_F32` | `native/include/scar_math_2e_core.inc` | All | Ganho máximo `0.25f` de gist associativo `W_fast` sob contexto disperso |
| `scar_core_tsallis15_vac_sqrt_k_f32` | `native/include/scar_math_2e_core.inc` | All | $\sqrt{\kappa}$ sanitizado para teste exato de vácuo epistêmico pré-`cap_gain` em 1 passo |
| `scar_core_tsallis15_vac_term_f32` | `native/include/scar_math_2e_core.inc` | All | Termo exato $\max(\frac{1}{2}z - \frac{1}{2}z_{\max} + \sqrt{\kappa}, 0)^2$ imune a `±FLT_MAX` para vácuo pré-`cap_gain` |
| `scar_core_tsallis15_vac_allows_cap_gain_f32` | `native/include/scar_math_2e_core.inc` | All | Predicado canônico fail-closed `isfinite(s_vac) && s_vac <= 1 - 1e-5` de permissão de `cap_gain` pré-vácuo |
| `SCAR_QW4_BIORTH_BUCKET_MASK_WORDS` | `native/include/scar_math_2e_core.inc` | All | Contagem exata `(SCAR_QW4_MAX_BIORTH_BUCKET_SLOTS + 31) >> 5` de palavras 32-bit do bitmask de balde Biorth |
| `scar_core_qw4_biorth_nope_enabled` | `native/include/scar_math_2e_core.inc` | All | Predicado canônico de ativação NoPE `hd > rot_dim && hd - rot_dim >= 32` sem underflow |
| `SCAR_QW4_BIORTH_MUT_NOPE_MIN_N2_F32` | `native/include/scar_math_2e_core.inc` | All | Piso `0.05f` de energia NoPE `||k_nope||_2^2` prevenindo falsos positivos `0/0` |
| `SCAR_QW4_BIORTH_MUT_VCOS_MAX_F32` | `native/include/scar_math_2e_core.inc` | All | Teto `0.80f` de cosseno de valor para confirmar mutação factual real antes de atenuar slot antigo |
| `scar_core_qw4_biorth_nope_cos_hit` | `native/include/scar_math_2e_core.inc` | All | Predicado de colisão NoPE (`cos_nope >= 0.975`, imune a AGX-FTZ e `FLT_MAX`, `0/0 -> 0`) |
| `scar_core_qw4_biorth_supersede_sal_f32` | `native/include/scar_math_2e_core.inc` | All | Atenuação exata $2^{-1}$ (`0.50x`) de saliência de slot Biorth substituído temporalmente |
| `SCAR_QW4_WFAST_LR_F32` | `native/include/scar_math_2e_core.inc` | All | Taxa fixa `0.25f` de atualização `W_fast` em `SCache MH` |
| `scar_core_qw4_biorth_ridge_f32` | `native/include/scar_math_2e_core.inc` | All | Ridge adaptativo de Gram Cholesky (`5e-3f` quando `bcnt > hd`, else `1e-3f`) |
| `SCAR_QW4_BIORTH_WOODBURY_REFRESH_PERIOD` | `native/include/scar_math_2e_core.inc` | All | Período `64u` de refresh Cholesky anti-drift de `G_inv` |
| `scar_core_qw4_biorth_woodbury_alpha_ok_f32` | `native/include/scar_math_2e_core.inc` | All | Predicado canônico fail-closed do denominador de Schur `alpha >= 0.25 * lam` |
| `scar_core_qw4_biorth_woodbury_diag_ok_f32` | `native/include/scar_math_2e_core.inc` | All | Predicado canônico fail-closed da diagonal `(G_inv)_{ii} in (0, 1.25 / lam]` (`Metal MSL` + `CUDA` + `test_metal_phase1.mm`) |
| `scar_core_qw4_biorth_woodbury_offdiag_ok_f32` | `native/include/scar_math_2e_core.inc` | All | Predicado canônico fail-closed Cauchy–Schwarz SPD `\|(G_inv)_{ij}\| <= 1.25 / lam` |
| `scar_core_qw4_biorth_proj_sq_ok_f32` | `native/include/scar_math_2e_core.inc` | All | Predicado canônico fail-closed `g^T G^{-1} g ∈ [-1e-4, 1.01]` em chaves unitárias |
| `SCAR_QW4_BIORTH_WOODBURY_DIAG_MAX_RATIO_F32` | `native/include/scar_math_2e_core.inc` | All | Fator de margem `1.25f` sobre `1/lam` nos predicados SPD de Woodbury |
| `scar_core_qw4_biorth_dd_is_normal_f32` | `native/include/scar_math_2e_core.inc` | All | Predicado canônico Law-7 `[2^-24, 1e6] U {0}` para caminho rápido 48-bit DD |
| `SCAR_QW4_BIORTH_KNORM_EXP_BIAS` | `native/include/scar_math_2e_core.inc` | All | Bias `256u` do expoente 9-bit empacotado em `sc_biorth_knorm` (`pack`/`unpack`) |
| `scar_core_qw4_knorm_pack_u32` | `native/include/scar_math_2e_core.inc` | All | Empacotador 0.0-ULP 32-bit `(nm, ne) -> uint32_t` de `||k_rot||_2` em `sc_biorth_knorm` |
| `scar_core_qw4_knorm_unpack_f32` | `native/include/scar_math_2e_core.inc` | All | Desempacotador branchless 32-bit `uint32_t -> (km, ke)` Law-7 exato |
| `scar_core_qw4_knorm_valid_u32` | `native/include/scar_math_2e_core.inc` | All | Validador fail-closed de expoente `eb ∈ [108, 392]` em `SCARQW4S v2 \| BIORTH_SLIM` |
| `scar_core_qw4_biorth_all_full` | `native/include/scar_math_2e_core.inc` | All | Predicado $\mathcal{O}(1)$ `kb <= 1 \|\| bcnt == kb * b_sub` dispensando mapeamento de baldes |
| `scar_core_qw4_biorth_geom_valid` | `native/include/scar_math_2e_core.inc` | All | Validador único `kb ∈ {1..128}` potência de 2 + `biorth_slots % kb == 0` + `b_sub ∈ [4,256]` |
| `scar_core_qw4_biorth_buckets_valid` | `native/include/scar_math_2e_core.inc` | All | Predicado único potência de 2 em `[1, SCAR_QW4_MAX_BIORTH_BUCKETS]` |
| `scar_core_qw4_walsh_mask8_f32` | `native/include/scar_math_2e_core.inc` | All | Paridade determinística 8-bit `mask8 -> ±1.0f` |
| `scar_core_qw4_walsh_sign0_f32` | `native/include/scar_math_2e_core.inc` | All | 1º caráter Walsh–Rademacher `H_8` (`+1/-1`) para particionamento de balde Biorth |
| `scar_core_qw4_walsh_sign1_f32` | `native/include/scar_math_2e_core.inc` | All | 2º caráter Walsh–Rademacher `H_8` para particionamento multi-balde Biorth |
| `scar_core_qw4_walsh_sign2_f32` | `native/include/scar_math_2e_core.inc` | All | 3º caráter Walsh–Rademacher `H_8` (`0xFF`) ortogonal |
| `scar_core_qw4_walsh_sign3_f32` | `native/include/scar_math_2e_core.inc` | All | 4º caráter Walsh–Rademacher `H_8` (`0x33`) ortogonal para `kb >= 16` |
| `scar_core_qw4_walsh_sign4_f32` | `native/include/scar_math_2e_core.inc` | All | 5º caráter Walsh–Rademacher `H_8` (`0x66`) ortogonal para `kb >= 32` |
| `scar_core_qw4_walsh_sign5_f32` | `native/include/scar_math_2e_core.inc` | All | 6º caráter Walsh–Rademacher `H_8` (`0x11`) ortogonal para `kb >= 64` |
| `scar_core_qw4_walsh_sign6_f32` | `native/include/scar_math_2e_core.inc` | All | 7º caráter Walsh–Rademacher `H_8` (`0x44`) ortogonal completando todos os `128` baldes `H_8` |
| `scar_core_qw4_biorth_bucket_from_proj` | `native/include/scar_math_2e_core.inc` | All | Mapeador determinístico `(p0..p6, kb) -> bk` sem PRNG para `kb ∈ {1..128}` |
| `scar_core_qw4_biorth_route_c_start` | `native/include/scar_math_2e_core.inc` | All | Canal inicial `SO(2)`-invariante `NoPE` (`rot_dim` quando `hd - rot_dim >= 32`, senão `0u`) para roteamento `H_8` |
| `scar_core_qw4_biorth_fallback_g2_f32` | `native/include/scar_math_2e_core.inc` | All | Projeção quadrática fail-closed `g^2 ∈ [0, 1]` (`scar_core_isfinite_f32` `sNaN`-safe + `\|g\|>=1 -> 1.0f`) no fallback `!ginv_ok` Biorth |
| `scar_qw4_biorth_fallback_g2_f64` | `native/include/scar_math_2e.h` | C/C++/CUDA | Wrapper FP64 `float-cast-overflow`-safe (`scar_isfinite_f64` + `\|g\| < 1.0` pré-cast `float`) para `!ginv_ok` Biorth |
| `scar_core_qw4_biorth_route_bucket_ex_f32` | `native/include/scar_math_2e_core.inc` | All | Roteador único `H_8` completo 7-caracteres sobre `[c_start..hd-1]` invariante a tempo próprio `SO(2)` |
| `scar_core_qw4_auto_biorth_buckets` | `native/include/scar_math_2e_core.inc` | All | Derivador determinístico de `biorth_buckets` potência de 2 (`>= 64` slots/balde preferencial) quando `--biorth-slots > 64` (`128->2, 256->4, 4096->64, 8192->128`) |
| `scar_core_qw4_sanitize_inv_temp_f32` | `native/include/scar_math_2e_core.inc` | All | Sanitizador Law-7 bit-a-bit de `inv_temp` (positivo finito ou `1.0f`, compartilhado por C99/Metal/CUDA Stage-1/Stage-3) |
| `scar_core_qw4_unscale_m8_2e_f32` | `native/include/scar_math_2e_core.inc` | All | Reescalador puro-inteiro `2^E` de margem `m_8` para escala raw-logit (`scaled_m8 / inv_temp`, 100% Apple AGX DAZ/FTZ-imune e overflow-safe) |
| `scar_core_qw4_biorth_supersede_eligible_f32` | `native/include/scar_math_2e_core.inc` | All | Predicado único de elegibilidade NoPE supersede (`evict_step > slot_birth && cand_sal >= slot_sal`) protegendo agulhas de alta saliência contra erosão por filler |
| `scar_core_qw4_map_biorth_slot_pref` | `native/include/scar_math_2e_core.inc` | All | Busca binária $\mathcal{O}(\log_2 k_b)$ compartilhada sobre prefix-sum `bpref[kb+1]` para mapeamento linear -> `(bk, m_loc)` |
| `scar_core_qw4_vec_cos_2e_f32_f16` | `native/include/scar_math_2e_core.inc` | All | Cosseno `2^E` Law-7 FTZ/overflow-imune entre vetor FP32 e `BIORTH_FP16` |
| `SCAR_QW4_SC_CTRL_BIORTH_FP16` | `native/include/scar_math_2e_core.inc` | All | Bit `0x08u` de `bank_ctrl_flags` habilitando `BIORTH_FP16` |
| `SCAR_QW4_SC_CTRL_CHUNK_BIT` | `native/include/scar_math_2e_core.inc` | All | Bit `0x01000000u` (bit 24) de `bank_ctrl_flags` habilitando `SCache` chunked paralelo `T_chunk <= 64` |
| `SCAR_QW4_SC_CTRL_Q_PRE_F16` | `native/include/scar_math_2e_core.inc` | All | Bit `0x02000000u` (bit 25) de `bank_ctrl_flags` habilitando leitura de `[q_meta \| q_f16]` pré-quantizado em `6p` |
| `SCAR_QW4_Q_PRE_F16_MIN_HD` | `native/include/scar_math_2e_core.inc` | All | Piso exato `4u` de `head_dim` garantindo `[q_meta \| q_f16] <= 4*t_cnt*n_q*hd` dentro de `d_work_e + o0_off` |
| `SCAR_QW4_SO2_PREP_QPRE_F16_BIT` | `native/include/scar_math_2e_core.inc` | All | Bit `0x80000000u` (bit 31) de `ScarGpuQw4ElemParams.aux1` habilitando pré-quantização `q_f16` fundida em `SCACHE_PREP_Q_SO2` |
| `scar_core_qw4_bank_ctrl_q_pre_f16` | `native/include/scar_math_2e_core.inc` | All | Extrator de `SCAR_QW4_SC_CTRL_Q_PRE_F16` em `bank_ctrl_flags` (`MSL 6p`) |
| `scar_core_qw4_so2_prep_rot_dim` | `native/include/scar_math_2e_core.inc` | All | Extrator mascarado `aux1 & ~BIT31` de `rot_dim` em `SCACHE_PREP_Q_SO2` protegendo ambos os ramos Q e K |
| `scar_core_qw4_so2_prep_qpre_f16` | `native/include/scar_math_2e_core.inc` | All | Extrator de `SCAR_QW4_SO2_PREP_QPRE_F16_BIT` em `SCACHE_PREP_Q_SO2` |
| `scar_core_qw4_sc_eff_pre_blk` | `native/include/scar_math_2e_core.inc` | All | Tamanho adaptativo de bloco SCache (`32u` para `b_cap_eff ∈ [128,255]` sob `can_chunk`, senão `64u`) |
| `scar_core_qw4_q_pre_f16_bytes` | `native/include/scar_math_2e_core.inc` | All | Footprint exato em bytes `t_cnt*n_q*(8 + 2*hd)` do payload `[q_meta \| q_f16]` em `d_work_e + o0_off` |
| `scar_core_qw4_bank_ctrl_biorth_fp16` | `native/include/scar_math_2e_core.inc` | All | Extrator `biorth_fp16` de `bank_ctrl_flags` (`MSL 6b/6p/6c/6c_chunk` + `CUDA`) |
| `scar_core_qw4_sc_pre_ctrl_chunk` | `native/include/scar_math_2e_core.inc` | All | Extrator `chunk_en` de `bank_ctrl_flags` (`MSL 6p/6a/6b`) |
| `scar_core_qw4_biorth_knorm_words` | `native/include/scar_math_2e_core.inc` | All | Contagem de words `uint32` do buffer `sc_biorth_knorm` (+ `bkvexp` co-localizado sob `BIORTH_FP16`) |
| `scar_core_qw4_biorth_bkvexp_off` | `native/include/scar_math_2e_core.inc` | All | Offset em words `uint32` de `bkvexp` co-localizado dentro de `sc_biorth_knorm` |
| `scar_core_qw4_work_sc_dl_off` | `native/include/scar_math_2e_core.inc` | All | Offset único em floats do scratch `d_L` de Cholesky dentro de `d_work_sc` |
| `scar_core_qw4_work_sc_chunk_rec_floats` | `native/include/scar_math_2e_core.inc` | All | Stride único `2*kv_out + 3*n_kv + 1` de registro chunk `6a -> 6b` incluindo `evict_step` |
| `scar_core_qw4_work_sc_chunk_off` | `native/include/scar_math_2e_core.inc` | All | Offset único em floats do stash chunk `6a -> 6b` em `d_work_sc` (`MSL 6a/6b`) |
| `SCAR_QW4_USCAR_DRAIN_KAPPA_F32` | `native/include/scar_math_2e_core.inc` | All | Limiar cosseno seletivo `0.60f` para drain automático `Biorth -> .uscar v2` |
| `SCAR_QW4_STATE_FLAG_BIORTH_FP16` | `native/include/scar_qw4_containers.h` | C/C++ | Bit `0x0020u` de `SCARQW4S v2` sinalizando `BIORTH_FP16` com payload `sc_bkvexp` Law-1 validado |
| `scar_core_f32_amax_exp_from_bits` | `native/include/scar_math_2e_core.inc` | All | Extrator de expoente `2^E` de `amax` por bits IEEE-754 subnormal-safe (`ring_fp16_exp` + `vec_cos_2e`) |
| `scar_core_qw4_vec_cos_2e_f32` | `native/include/scar_math_2e_core.inc` | All | Cosseno `2^E` Law-7 FTZ/overflow-imune para dedup guardado por valor |
| `SCAR_QW4_USCAR_INJ_SCALE_F32` | `native/include/scar_math_2e_core.inc` | All | Escala de injeção `.uscar v2` (`0.5f`) compartilhada entre C99 e Metal (`k_qw4_elem_op` `mode==5u`) |
| `SCAR_QW4_USCAR_REMEMBER_KAPPA_F32` | `native/include/scar_math_2e_core.inc` | All | Limiar cosseno padrão (`0.25f`) de cartuchos Online RRR |
| `SCAR_QW4_USCAR_RIDGE_LAMBDA_F32` | `native/include/scar_math_2e_core.inc` | All | Regularização ridge padrão (`0.05f`) de cartuchos Online RRR |
| `SCAR_QW4_USCAR_MAX_OBS` | `native/include/scar_math_2e_core.inc` | All | Teto `64u` de observações Online RRR garantindo caminho Dual Thin-QR `< 3 ms` |
| `SCAR_QW4_USCAR_DEFAULT_RANK` | `native/include/scar_math_2e_core.inc` | All | Posto padrão `8u` de cartuchos `.uscar v2` |
| `SCAR_QW4_SC_USCAR_BIT_QUERY` | `native/include/scar_math_2e_core.inc` | All | Bit `1u` de `ScarGpuQw4ScacheParams.has_uscar` habilitando cálculo `qu_D` |
| `SCAR_QW4_SC_USCAR_BIT_DRAIN` | `native/include/scar_math_2e_core.inc` | All | Bit `2u` de `ScarGpuQw4ScacheParams.has_uscar` habilitando gravação Zero-Sync de evicções Biorth |
| `SCAR_QW4_RRR_DRAIN_RING_CAP` | `native/include/scar_math_2e_core.inc` | All | Capacidade saturante por cabeça KV (`256u`) do anel de drain `Biorth -> .uscar v2` |
| `SCAR_QW4_RRR_DRAIN_MIN_BATCH` | `native/include/scar_math_2e_core.inc` | All | Lote mínimo padrão (`8u`) para disparo de drain Online RRR |
| `SCAR_QW4_RRR_DRAIN_RING_HASHES` | `native/include/scar_math_2e_core.inc` | All | Número de hashes rotativos (`64u`) do anel de drain automático |
| `SCAR_QW4_RRR_DRAIN_HASH_BASE` | `native/include/scar_math_2e_core.inc` | All | Base reservada `0x5252524452414940ULL` de cartuchos auto-RRR |
| `SCAR_QW4_RRR_DRAIN_HASH_MASK` | `native/include/scar_math_2e_core.inc` | All | Máscara `0xFFFFFFFFFFFFFFC0ULL` (`[BASE..BASE+63]`) de proteção do namespace reservado auto-RRR |
| `SCAR_QW4_RRR_DRAIN_WINDOW_OBS` | `native/include/scar_math_2e_core.inc` | All | Tamanho de janela temporal coerente `16u` obs para cartuchos rank-8 em `scar_qw4_drain_biorth_ring_to_uscar` |
| `SCAR_QW4_RRR_DRAIN_MAX_WINDOWS` | `native/include/scar_math_2e_core.inc` | All | Teto `8u` janelas temporais por chamada de drain |
| `SCAR_QW4_AUTO_RRR_PREFILL_STRIDE` | `native/include/scar_math_2e_core.inc` | All | Passo canônico `2048u` tokens de drain `--auto-rrr` entre chunks de prefill |
| `scar_core_qw4_uscar_anchor_sc_ord` | `native/include/scar_math_2e_core.inc` | All | Camada âncora canônica a `3/4` de profundidade (`(3*(N-1))/4`) |
| `UScarStatsV2` | `native/include/scar_api.h` | C/C++ | Struct de estatísticas Law-1 verificadas de store `.uscar v2` |
| `uscar_v2_get_stats` | `native/include/scar_api.h` | C/C++ | Consulta fail-closed de `UScarStatsV2` + `state_fp` |
| `scar_qw4_build_causal_fact_targets_f32` | `native/include/scar_qw4_engine.h` | C/C++ | Síntese causal de alvos por média-sufixo linear + teto RMS trust-region |
| `scar_qw4_gqa_lift_kv_to_d_f32` | `native/include/scar_qw4_engine.h` | C/C++ | Elevação adjunta GQA `(k_ev, v_ev) -> (q_D, y_D)` normalizada `2^E` |
| `SCAR_QW4_USCAR_REMEMBER_MAX_TOKENS` | `native/include/scar_math_2e_core.inc` | All | Teto `1024u` de tokens em `remember_tokens` |
| `scar_core_qw4_rrr_drain_rec_floats` | `native/include/scar_math_2e_core.inc` | All | Stride único `2*hd + 2` de registro do anel drain Biorth |
| `scar_core_qw4_uscar_cap_row_floats` | `native/include/scar_math_2e_core.inc` | All | Stride único `2*D + 4` de linha de captura Online RRR |
| `scar_qw4_drain_biorth_ring_to_uscar` | `native/include/scar_qw4_engine.h` | C/C++ | Helper único de drain Biorth -> `.uscar v2` + proteção full-store |
| `SCAR_QW4_SC_PRE_BLK` | `native/include/scar_math_2e_core.inc` | All | Tamanho de bloco `64u` tokens do pré-cálculo GQA-8 SGM de scores SCache |
| `SCAR_QW4_SC_PRE_SGM_K_TILE` | `native/include/scar_math_2e_core.inc` | All | Largura de tile `32u` chaves de `k_qw4_scache_score_precomp` GQA-8 SGM |
| `SCAR_QW4_SC_RECALL_FAST_CANDS` | `native/include/scar_math_2e_core.inc` | All | Capacidade SRAM `64u` do tile de compactação de candidatos e acumulação V em `k_qw4_scache_mh_recall` |
| `scar_core_qw4_pack_sc_pre_ctrl` | `native/include/scar_math_2e_core.inc` | All | Empacotador `(pre_en, sub_b_or_tblk)` nos bits `[16..23]` de `bank_ctrl_flags` |
| `scar_core_qw4_sc_pre_ctrl_en` | `native/include/scar_math_2e_core.inc` | All | Extrator `pre_en` dos bits superiores de `bank_ctrl_flags` (`MSL 6a/6b/6c`) |
| `scar_core_qw4_sc_pre_ctrl_sub_b` | `native/include/scar_math_2e_core.inc` | All | Extrator `sub_b`/`t_blk` de `bank_ctrl_flags` (`MSL precomp/6c`) |
| `scar_core_qw4_sc_dirty_ring_words` | `native/include/scar_math_2e_core.inc` | All | Contagem de words `uint32` do bitset dirty de slots físicos Ring |
| `scar_core_qw4_sc_dirty_biorth_words` | `native/include/scar_math_2e_core.inc` | All | Contagem de words `uint32` por cabeça KV do bitset dirty Biorth |
| `scar_core_qw4_sc_dirty_log_words` | `native/include/scar_math_2e_core.inc` | All | Tamanho total em words `uint32` do bitset dirty `Ring + n_kv*Biorth` |
| `scar_core_qw4_dn_v_tile` | `native/include/scar_math_2e_core.inc` | All | Geometria única `V_TILE` (`8/4/vd`) de `k_qw4_deltanet_recur_batch` |
| `scar_core_qw4_chunk_meta_pack_u32` | `native/include/scar_math_2e_core.inc` | All | Empacotador único de metadado `valid|bucket` de handoff `6a -> 6b` em `chunk_stash` (`MSL 6a`) |
| `scar_core_qw4_chunk_meta_valid` | `native/include/scar_math_2e_core.inc` | All | Extrator único de bit `valid` de metadado `chunk_stash` (`MSL 6b`) |
| `scar_core_qw4_chunk_meta_bucket` | `native/include/scar_math_2e_core.inc` | All | Extrator único de índice de bucket `[0..127]` de metadado `chunk_stash` (`MSL 6b`) |
| `SCAR_QW4_SC_META_HDR_LEN` | `native/include/scar_math_2e_core.inc` | All | Cabeçalho fixo `8u` `uint32` do buffer GPU `d_sc_meta` |
| `SCAR_QW4_SC_META_PER_KV` | `native/include/scar_math_2e_core.inc` | All | Stride `4u` `uint32` por cabeça KV em `d_sc_meta` |
| `SCAR_QW4_SC_META_INNOV_IDX` | `native/include/scar_math_2e_core.inc` | All | Índice `3u` de `scache_innovation` em `d_sc_meta` |
| `scar_core_qw4_sc_meta_len` | `native/include/scar_math_2e_core.inc` | All | Tamanho `8 + 4 * n_kv` do buffer `d_sc_meta` |
| `SCAR_QW4_SC_META_BIORTH_EVICT_IDX` | `native/include/scar_math_2e_core.inc` | All | Índice de cabeçalho `5u` de `d_sc_meta` sinalizando `evict_flag` entre 6a e 6b |
| `SCAR_QW4_SC_META_KV_BCNT_OFF` | `native/include/scar_math_2e_core.inc` | All | Offset `0u` de `bcnt` no bloco por cabeça KV de `d_sc_meta` |
| `SCAR_QW4_SC_META_KV_SEMA_OFF` | `native/include/scar_math_2e_core.inc` | All | Offset `1u` de `surp_ema` (bits f32) no bloco por cabeça KV de `d_sc_meta` |
| `SCAR_QW4_SC_META_KV_GINV_VALID_OFF` | `native/include/scar_math_2e_core.inc` | All | Offset `2u` da flag de validade de `G_inv` (`0` = reconstruir via Cholesky, `1` = Woodbury pronto) |
| `SCAR_QW4_SC_META_KV_GINV_WRITES_OFF` | `native/include/scar_math_2e_core.inc` | All | Offset `3u` do contador de escritas Woodbury de `G_inv` |
| `scar_core_qw4_ring_age_u32` | `native/include/scar_math_2e_core.inc` | All | Idade circular exata de slot no `SlidingRing` |
| `SCAR_QW4_MAX_RING_BANKS` | `native/include/scar_math_2e_core.inc` | All | Teto canônico `8u` de bancos `ScarRingBank` disjuntos |
| `SCAR_QW4_BANK_EPHEMERAL` | `native/include/scar_math_2e_core.inc` | All | Flag `0x01u` de banco efêmero (`0 B` em `SCARQW4S v2`, proíbe `PROMOTE`) |
| `SCAR_QW4_BANK_PROMOTE` | `native/include/scar_math_2e_core.inc` | All | Flag `0x02u` habilitando promoção de evicção do banco para `W_fast`/`Biorth`/`.uscar` |
| `SCAR_QW4_BANK_ACTIVE_MASK` | `native/include/scar_math_2e_core.inc` | All | Máscara `EPHEMERAL \| PROMOTE \| ELASTIC \| SUPERSEDE \| FREEZE_ONCE` de políticas ativas fail-closed |
| `SCAR_QW4_BANK_ELASTIC` | `native/include/scar_math_2e_core.inc` | All | Flag `0x04u` de evicção elástica 2-Zonas em Bank 0 e `EPHEMERAL` ThinkRing (`cap >= 16`) |
| `SCAR_QW4_ELASTIC_MIN_CAP` | `native/include/scar_math_2e_core.inc` | All | Capacidade mínima `16u` de Bank 0 e `EPHEMERAL` ThinkRing para modo elástico 2-Zonas |
| `SCAR_QW4_SC_CTRL_RING_ELASTIC` | `native/include/scar_math_2e_core.inc` | All | Bit `0x04u` de `bank_ctrl_flags` sinalizando 2-Zonas elástico (Bank 0 / `EPHEMERAL` ThinkRing) |
| `scar_core_qw4_bank_ctrl_elastic` | `native/include/scar_math_2e_core.inc` | All | Extrator `ring_elastic` de `bank_ctrl_flags` |
| `scar_core_qw4_ring_aux_has_birth` | `native/include/scar_math_2e_core.inc` | All | Predicado único `(nb >= 2 \|\| is_elastic)` de alocação/leitura de `ring_birth` |
| `scar_core_qw4_elastic_tail_len` | `native/include/scar_math_2e_core.inc` | All | Cauda FIFO protegida exata `(cap >= 16) ? (cap >> 2) : 0u` do modo elástico 2-Zonas |
| `SCAR_QW4_REACTIVE_MAX_PERIOD` | `native/include/scar_math_2e_core.inc` | All | Período máximo `16u` de detecção de ciclo reativo |
| `SCAR_QW4_REACTIVE_DEFAULT_PEN_F32` | `native/include/scar_math_2e_core.inc` | All | Penalidade padrão `0.35f` do anti-loop reativo quando `anti_loop_pen == 0` |
| `scar_core_qw4_top8_margin_term_f32` | `native/include/scar_math_2e_core.inc` | All | Termo overflow-safe `0.5*(z0 - zk)/k_cap` da margem `m_8` |
| `scar_core_qw4_top8_margin_finish_f32` | `native/include/scar_math_2e_core.inc` | All | Finalizador `2.0 * half_acc` da margem `m_8` |
| `scar_core_qw4_adaptive_inv_temp_f32` | `native/include/scar_math_2e_core.inc` | All | Multiplicador Zero-Sync `1 + gain / (1 + 6 * m_8)` de auto-temperatura |
| `scar_core_qw4_samp_cycle_rpos` | `native/include/scar_math_2e_core.inc` | All | Extrator `rpos` de `ScarGpuQw4SampleParams.cycle_meta` |
| `scar_core_qw4_samp_cycle_period` | `native/include/scar_math_2e_core.inc` | All | Extrator `cyc_period` de `ScarGpuQw4SampleParams.cycle_meta` |
| `scar_core_qw4_recent_chron_idx` | `native/include/scar_math_2e_core.inc` | All | Índice cronológico `0..rlen-1` no anel circular `recent_tokens` |
| `SCAR_QW4_BANK_SUPERSEDE` | `native/include/scar_math_2e_core.inc` | All | Flag `0x08u` de `ArtifactRing` com compactação cronológica sem buracos por `ring_tag` |
| `SCAR_QW4_BANK_FREEZE_ONCE` | `native/include/scar_math_2e_core.inc` | All | Flag `0x10u` de `GoalPin` write-once com transbordo transparente para Bank 0 |
| `SCAR_QW4_ROUTE_BANK_MASK` | `native/include/scar_math_2e_core.inc` | All | Máscara `0x07u` de banco em `route_ids[]` |
| `SCAR_QW4_ROUTE_SUPERSEDE_BEFORE` | `native/include/scar_math_2e_core.inc` | All | Bit `0x40u` de fronteira supersede-before-write em `route_ids[]` |
| `SCAR_QW4_ROUTE_CLEAR_BEFORE` | `native/include/scar_math_2e_core.inc` | All | Bit `0x80u` de fronteira clear-before-write (`DiagRing`) em `route_ids[]` |
| `SCAR_QW4_SC_CTRL_RING_FP16` | `native/include/scar_math_2e_core.inc` | All | Bit `0x01u` de `bank_ctrl_flags` habilitando `Ring K/V FP16` |
| `SCAR_QW4_SC_CTRL_HAS_RING_TAG` | `native/include/scar_math_2e_core.inc` | All | Bit `0x02u` de `bank_ctrl_flags` sinalizando `ring_tag` em `ring_aux` |
| `SCAR_QW4_SC_CTRL_CLEAR_SHIFT` | `native/include/scar_math_2e_core.inc` | All | Shift `8u` da máscara `clear_mask` em `bank_ctrl_flags` |
| `scar_core_qw4_pack_bank_ctrl` | `native/include/scar_math_2e_core.inc` | All | Empacotador `(ring_fp16, has_tag, ring_elastic, clear_mask)` -> `ScarGpuQw4ScacheParams.bank_ctrl_flags` |
| `scar_core_qw4_bank_ctrl_ring_fp16` | `native/include/scar_math_2e_core.inc` | All | Extrator `ring_fp16` de `bank_ctrl_flags` |
| `scar_core_qw4_bank_ctrl_has_tag` | `native/include/scar_math_2e_core.inc` | All | Extrator `has_tag` de `bank_ctrl_flags` |
| `scar_core_qw4_bank_ctrl_clear_mask` | `native/include/scar_math_2e_core.inc` | All | Extrator `clear_mask` de `bank_ctrl_flags` |
| `scar_core_qw4_ring_aux_birth_off` | `native/include/scar_math_2e_core.inc` | All | Offset único de `ring_birth` dentro de `ring_aux` |
| `scar_core_qw4_ring_aux_tag_off` | `native/include/scar_math_2e_core.inc` | All | Offset único de `ring_tag` dentro de `ring_aux` |
| `scar_core_qw4_ring_aux_kvexp_off` | `native/include/scar_math_2e_core.inc` | All | Offset único de `ring_kv_exp` dentro de `ring_aux` |
| `scar_core_qw4_ring_aux_rows` | `native/include/scar_math_2e_core.inc` | All | Total de linhas `uint32[ring_len]` co-locadas em `ring_aux` |
| `SCAR_QW4_DEFAULT_CLI_RING_LEN` | `native/include/scar_math_2e_core.inc` | All | Padrão CLI `512u` preservando `K=1` `0.0-ULP` com `MAX=2048u` |
| `SCAR_QW4_SC_META_EVICT_STEP_IDX` | `native/include/scar_math_2e_core.inc` | All | Índice `6u` de `d_sc_meta` repassando `evict_step = ring_birth[gslot]` de `6a` para `6b` |
| `SCAR_QW4_SC_META_EVICT_BANK_IDX` | `native/include/scar_math_2e_core.inc` | All | Índice `7u` de `d_sc_meta` registrando o banco evictado |
| `SCAR_QW4_SC_META_BANK_WORDS` | `native/include/scar_math_2e_core.inc` | All | Stride `4u` `uint32` por `ScarRingBank` em `d_sc_meta` e `sc_bank_state` |
| `SCAR_QW4_SC_META_BANK_RPOS_OFF` | `native/include/scar_math_2e_core.inc` | All | Offset `0u` de `rpos` por banco em `d_sc_meta`/`sc_bank_state` |
| `SCAR_QW4_SC_META_BANK_RVAL_OFF` | `native/include/scar_math_2e_core.inc` | All | Offset `1u` de `rval` por banco em `d_sc_meta`/`sc_bank_state` |
| `SCAR_QW4_SC_META_BANK_WC_OFF` | `native/include/scar_math_2e_core.inc` | All | Offset `2u` de `write_count` por banco em `d_sc_meta`/`sc_bank_state` |
| `SCAR_QW4_SC_META_BANK_FLAGS_OFF` | `native/include/scar_math_2e_core.inc` | All | Offset `3u` de flags/pad por banco em `d_sc_meta`/`sc_bank_state` |
| `SCAR_QW4_SC_META_BSPEC_OFFSET_OFF` | `native/include/scar_math_2e_core.inc` | All | Offset `0u` de `offset` no espelho `bank_spec` de `d_sc_meta` |
| `SCAR_QW4_SC_META_BSPEC_CAP_OFF` | `native/include/scar_math_2e_core.inc` | All | Offset `1u` de `cap` no espelho `bank_spec` de `d_sc_meta` |
| `SCAR_QW4_SC_META_BSPEC_POL_OFF` | `native/include/scar_math_2e_core.inc` | All | Offset `2u` de `policy_flags` no espelho `bank_spec` de `d_sc_meta` |
| `scar_core_qw4_sc_meta_kv_off` | `native/include/scar_math_2e_core.inc` | All | Offset unificado `(hkv, bkt, num_buckets)` em `d_sc_meta` |
| `scar_core_qw4_sc_meta_bank_state_off` | `native/include/scar_math_2e_core.inc` | All | Offset unificado `bank_state[b]` em `d_sc_meta` |
| `scar_core_qw4_sc_meta_bank_spec_off` | `native/include/scar_math_2e_core.inc` | All | Offset unificado `bank_spec[b]` em `d_sc_meta` |
| `scar_core_qw4_sc_meta_len_ex` | `native/include/scar_math_2e_core.inc` | All | Tamanho estendido `d_sc_meta` suportando `K` bancos e `K_b` baldes Biorth |
| `scar_core_qw4_pack_bank_cfg` | `native/include/scar_math_2e_core.inc` | All | Empacotador bit-a-bit `(num_banks, write_bank, read_mask, biorth_buckets)` em `ScarGpuQw4ScacheParams.bank_cfg` |
| `scar_core_qw4_bank_cfg_num_banks` | `native/include/scar_math_2e_core.inc` | All | Extrator de `num_banks >= 1` de `bank_cfg` |
| `scar_core_qw4_bank_cfg_write_bank` | `native/include/scar_math_2e_core.inc` | All | Extrator de `write_bank` de `bank_cfg` |
| `scar_core_qw4_bank_cfg_read_mask` | `native/include/scar_math_2e_core.inc` | All | Extrator de `read_mask` (`0 -> 0xFF`) de `bank_cfg` |
| `scar_core_qw4_bank_cfg_biorth_buckets` | `native/include/scar_math_2e_core.inc` | All | Extrator de `biorth_buckets >= 1` de `bank_cfg` |
| `scar_core_qw4_ring_birth_age_u32` | `native/include/scar_math_2e_core.inc` | All | Idade global exata via `ring_birth[gslot]` para bancos não-consecutivos |
| `ScarQw4RingBankSpec` | `native/include/scar_gpu_abi_structs.inc` | All | Descritor ABI 16B de `ScarRingBank` (`offset, cap, policy_flags, pad0`) compartilhado em todos os backends e `SCARQW4S v2` |
| `SCAR_QW4_HIER_BLOCK_SHIFT` | `native/include/scar_math_2e_core.inc` | All | Shift `5u` (`32` slots/bloco) da hierarquia `MasterCtrlRing` |
| `SCAR_QW4_HIER_BLOCK_SIZE` | `native/include/scar_math_2e_core.inc` | All | Tamanho fixo `32u` slots por bloco selado `MasterCtrlRing` |
| `SCAR_QW4_HIER_BLOCK_MASK` | `native/include/scar_math_2e_core.inc` | All | Máscara `31u` de fronteira de selagem de bloco `MasterCtrlRing` |
| `SCAR_QW4_HIER_MAX_BLOCKS` | `native/include/scar_math_2e_core.inc` | All | Teto `64u` blocos selados (`2048/32`) para `s_blk_elig`/`s_blk_pruned` |
| `SCAR_QW4_HIER_BALL_META_FLOATS` | `native/include/scar_math_2e_core.inc` | All | Cabeçalho 16B (`4u` floats: `r_rot, r_nope, valid_f32, c_norm`) alinhando `c_B` a `float4` |
| `SCAR_QW4_HIER_BALL_R_ROT_OFF` | `native/include/scar_math_2e_core.inc` | All | Offset `0u` de `r_rot` no cabeçalho de bola `MasterCtrlRing` |
| `SCAR_QW4_HIER_BALL_R_NOPE_OFF` | `native/include/scar_math_2e_core.inc` | All | Offset `1u` de `r_nope` no cabeçalho de bola `MasterCtrlRing` |
| `SCAR_QW4_HIER_BALL_VALID_OFF` | `native/include/scar_math_2e_core.inc` | All | Offset `2u` de `valid_f32` (`0.0f`/`1.0f`) no cabeçalho de bola |
| `SCAR_QW4_HIER_BALL_CNORM_OFF` | `native/include/scar_math_2e_core.inc` | All | Offset `3u` de `c_norm` no cabeçalho de bola |
| `SCAR_QW4_HIER_INV_BLOCK_F32` | `native/include/scar_math_2e_core.inc` | All | Fator exato `2^-5 = 0.03125f` de pré-escala do centroide de 32 slots |
| `SCAR_QW4_HIER_FP16_EXP_LIMIT` | `native/include/scar_math_2e_core.inc` | All | Limite `100` de `k_exp` FTZ-imune em selagem `ring_fp16` |
| `SCAR_QW4_HIER_MIN_NORM_BITS_U32` | `native/include/scar_math_2e_core.inc` | All | Piso normal `2^-100` (`0x0D800000u`) AGX-FTZ-imune para selagem FP32 |
| `SCAR_QW4_HIT_BUF_WORDS` | `native/include/scar_math_2e_core.inc` | All | Tamanho `8u` words (`32B`) do buffer `d_uscar_hits` |
| `SCAR_QW4_HIT_BUF_STRIDE` | `native/include/scar_math_2e_core.inc` | All | Stride `4u` words (`16B`) entre passo final e acumulador prefill em `d_uscar_hits` |
| `SCAR_QW4_HIT_BUF_USCAR_OFF` | `native/include/scar_math_2e_core.inc` | All | Offset `0u` de hits `.uscar v2` em `d_uscar_hits` |
| `SCAR_QW4_HIT_BUF_PRUNED_OFF` | `native/include/scar_math_2e_core.inc` | All | Offset `1u` de blocos podados `hier_pruned_blocks` em `d_uscar_hits` |
| `SCAR_CS_BALL_EPS_F32` | `native/include/scar_math_2e_core.inc` | All | Margem relativa `1e-4f` de cota Cauchy-Schwarz e poda `Tsallis-1.5` |
| `SCAR_CS_SAT_CEIL_F32` | `native/include/scar_math_2e_core.inc` | All | Teto finito anti-saturação `1.0e37f` em selagem e cota Cauchy-Schwarz |
| `scar_core_qw4_hier_num_blocks` | `native/include/scar_math_2e_core.inc` | All | Contagem de blocos seláveis `ring_len >> 5` |
| `scar_core_qw4_hier_ball_stride` | `native/include/scar_math_2e_core.inc` | All | Stride `hd + 4u` floats por bola `MasterCtrlRing` |
| `scar_core_qw4_hier_should_seal_block` | `native/include/scar_math_2e_core.inc` | All | Gatilho único overflow-safe 64-bit de selagem/re-selagem `MasterCtrlRing` (`(gslot & 31) == 31 \|\| elastic_evict`, `C99 == MSL == CUDA`) |
| `scar_core_qw4_uscar_q_fold` | `native/include/scar_math_2e_core.inc` | All | Fator floor `>= 1u` de dobra GQA `o_in / d_model` sem OOB `o_in < d_model` para consulta/captura `.uscar v2` |
| `scar_core_qw4_fold_mean_2e_f32` | `native/include/scar_math_2e_core.inc` | All | Média dobrada `2^E` FTZ-imune em `q_fold` tiles de passo `D` para consulta/captura `.uscar v2` |
| `scar_core_cs_ball_upper_bound_f32` | `native/include/scar_math_2e_core.inc` | All | Cota superior fail-closed Cauchy-Schwarz com guarda `c_norm` anti-cancelamento (`Qw4 C99/MSL/CUDA` + `ScarPhysicalSCacheO1`) |
| `scar_core_tsallis15_can_prune_f32` | `native/include/scar_math_2e_core.inc` | All | Predicado exato fail-closed de poda `Tsallis-1.5` `0.0-ULP` (`Qw4 C99/MSL/CUDA` + `ScarPhysicalSCacheO1`) |
| `SCAR_QW4_DEFAULT_CLI_MULTI_BANK_RING_LEN` | `native/include/scar_math_2e_core.inc` | All | Comprimento aditivo CLI `1280u` para perfis multi-banco (`think`/`agent`/`agent-pro`) preservando `512u` no modo `single` |
| `SCAR_QW4_SPEC_MAX_4G_HOPS` | `native/include/scar_math_2e_core.inc` | All | Limite `4u` de saltos na cadeia reversa `prev4[32768]` de colisões 4-grama em `ScarQw4TokenDrafter` |
| `SCAR_QW4_SPEC_LOW_M8_THRESH_F32` | `native/include/scar_math_2e_core.inc` | All | Limiar calibrado `1.50f` na escala bruta de `cap_margin_m8` para estrangulamento especulativo `<= 4` |
| `SCAR_QW4_RING_ATTN_RAMP_MIN_AGE` | `native/include/scar_math_2e_core.inc` | All | Idade mínima `4u` da rampa inteira pura `[4..16]` de acumulação Q15 no anel `SCache` |
| `SCAR_QW4_RING_NB_RADIUS` | `native/include/scar_math_2e_core.inc` | All | Raio `8u` de lookahead de vizinhos do anel em Q15 (`+1..+8` FIFO; `+-1..+-8` filtrado por birth futuro) |
| `SCAR_QW4_RING_NB_MAX_BIRTH_DIFF` | `native/include/scar_math_2e_core.inc` | All | Delta máximo `12u` de `birth_step` futuro no lookahead de vizinhos do anel (`birth_opt != NULL`) |
| `scar_core_qw4_ring_age_scale_q15_u32` | `native/include/scar_math_2e_core.inc` | All | Escalador inteiro puro `0-ULP` da rampa Q15 de idade `[4..16]` (`C99 == Metal == CUDA`) |
| `scar_core_qw4_ring_nb_merge_q15_u32` | `native/include/scar_math_2e_core.inc` | All | Fusão `max(q_self, max_nb >> 1)` em Q15 bruto antes de `attn_sat_sal` (`C99 == Metal == CUDA`) |
| `scar_core_qw4_ring_future_within_u32` | `native/include/scar_math_2e_core.inc` | All | Predicado unsigned sem overflow `1 <= b_cand - b_evict <= max_diff` para vizinhos futuros do anel |
| `scar_core_qw4_ring_nb_max_q15_u32` | `native/include/scar_math_2e_core.inc` | All | Varredor único de vizinhos do anel em Q15 (`+1..+8` FIFO; `+-1..+-8` filtrado por birth futuro `1..12`; `C99 == Metal == CUDA`) |
| `scar_core_qw4_bank_should_elastic_evict` | `native/include/scar_math_2e_core.inc` | All | Predicado único de despejo elástico por banco (`Bank 0` após `sink_cnt >= sink_len`; `EPHEMERAL` `b > 0` imediato) |
| `scar_core_qw4_biorth_nope_cos_score_f32` | `native/include/scar_math_2e_core.inc` | All | Cosseno NoPE exato sem overflow até `FLT_MAX` em `{0} U [0.975, 1.0]` para seleção Top-1 de supersede (`C99 == Metal == CUDA`) |

### Estado 2 — Uso Único (`<= 1` uso direto ou `1` TU local, Alvo de Promoção Definido)
| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `SCAR_QW4_BIORTH_SPAN_MOM_F32` | `native/include/scar_math_2e_core.inc` | Momento causal FIR `0.65f` calibrado para horizonte longo, `1×` em `scar_core_qw4_biorth_sal_ema_f32` |
| `SCAR_QW4_MAX_CHUNK_JOINT_SLOTS` | `native/include/scar_math_2e_core.inc` | `10312u` = `SCAR_QW4_MAX_JOINT_SLOTS + 64u`, `1×` em `k_qw4_scache_mh_recall_chunk` |
| `SCAR_QW4_SC_CTRL_HAS_Q_GATE` | `native/include/scar_math_2e_core.inc` | Bit `0x10u` de `bank_ctrl_flags` para `q_stride` em `6c_chunk` |
| `scar_core_qw4_bank_ctrl_has_q_gate` | `native/include/scar_math_2e_core.inc` | Extrator `has_q_gate` de `bank_ctrl_flags`, `1×` em `k_qw4_scache_mh_recall_chunk` |
| `SCAR_QW4_BIORTH_AGE_SPAN_F32` | `native/include/scar_math_2e_core.inc` | `1.0f - SCAR_QW4_BIORTH_AGE_FLOOR_F32 = 0.15f`, `1×` em `scar_core_qw4_biorth_age_factor_f32` |
| `SCAR_TSALLIS15_VAC_SUM_CEIL_F32` | `native/include/scar_math_2e_core.inc` | `1.0f - 1.0e-5f`, `1×` em `scar_core_tsallis15_vac_allows_cap_gain_f32` |
| `SCAR_QW4_BIORTH_MUT_MIN_NOPE_DIM` | `native/include/scar_math_2e_core.inc` | `32u`, `1×` em `scar_core_qw4_biorth_nope_enabled` |
| `SCAR_QW4_BIORTH_MUT_NOPE_COS_F32` | `native/include/scar_math_2e_core.inc` | `0.975f`, `1×` em `scar_core_qw4_biorth_nope_cos_hit` |
| `SCAR_QW4_BIORTH_MUT_ATTEN_F32` | `native/include/scar_math_2e_core.inc` | `0.50f` (`2^-1`), `1×` em `scar_core_qw4_biorth_supersede_sal_f32` |
| `SCAR_QW4_BIORTH_WOODBURY_ALPHA_MIN_RATIO_F32` | `native/include/scar_math_2e_core.inc` | `0.25f`, `1×` em `scar_core_qw4_biorth_woodbury_alpha_ok_f32` |
| `SCAR_QW4_BIORTH_DD_ABS_MAX_BITS` | `native/include/scar_math_2e_core.inc` | `0x49742400u` = `1e6f`, `1×` em `scar_core_qw4_biorth_dd_is_normal_f32` |
| `SCAR_QW4_BIORTH_KNORM_EB_MIN` | `native/include/scar_math_2e_core.inc` | `108u` = `e=-148`, `1×` em `scar_core_qw4_knorm_valid_u32` |
| `SCAR_QW4_BIORTH_KNORM_EB_MAX` | `native/include/scar_math_2e_core.inc` | `392u` = `e=+136`, `1×` em `scar_core_qw4_knorm_valid_u32` |
| `SCAR_QW4_RRR_DRAIN_REC_META_FLOATS` | `native/include/scar_math_2e_core.inc` | `2u`, `1×` em `scar_core_qw4_rrr_drain_rec_floats` |
| `SCAR_QW4_USCAR_CAP_ROW_PAD_FLOATS` | `native/include/scar_math_2e_core.inc` | `4u`, `1×` em `scar_core_qw4_uscar_cap_row_floats` |
| `SCAR_QW4_USCAR_DRAIN_GAIN_F32` | `native/include/scar_math_2e_core.inc` | `0.20f`, `1×` em `scar_qw4_drain_biorth_ring_to_uscar` |
| `SCAR_QW4_DEFAULT_CLI_BIORTH_SLOTS` | `native/include/scar_math_2e_core.inc` | Padrão CLI `256u` |
| `SCAR_QW4_SC_CTRL_PRE_EN_BIT` | `native/include/scar_math_2e_core.inc` | Bit `0x00010000u` de `bank_ctrl_flags` para `pre_en` |
| `SCAR_QW4_SC_CTRL_PRE_SUB_SHIFT` | `native/include/scar_math_2e_core.inc` | Shift `17u` de `sub_b`/`t_blk` em `bank_ctrl_flags` |
| `SCAR_QW4_SC_CTRL_PRE_SUB_MASK` | `native/include/scar_math_2e_core.inc` | Máscara 7-bit `0x7Fu` de `sub_b`/`t_blk` em `[0..127]` em `bank_ctrl_flags` |
| `SCAR_QW4_REACTIVE_MAX_PEN_F32` | `native/include/scar_math_2e_core.inc` | Teto `8.0f` de penalidade reativa, `1×` em `scar_qw4_reactive_pen_f32` |
| `SCAR_QW4_ROUTE_KNOWN_MASK` | `native/include/scar_math_2e_core.inc` | Máscara `0xC7u` de bits válidos em `route_ids[]`, `1×` em `scar_qw4_validate_route_step` |
| `scar_core_qw4_pack_samp_cycle_meta` | `native/include/scar_math_2e_core.inc` | Empacotador `(rpos, cyc_period)` em `ScarGpuQw4SampleParams.cycle_meta`, `1×` em `scar_qw4_init_gpu_sample_params` |
| `SCAR_CS_PRUNE_MARGIN_F32` | `native/include/scar_math_2e_core.inc` | Margem absoluta `1e-3f` em `scar_core_tsallis15_can_prune_f32` |
| `SCAR_QW4_USCAR_TARGET_GAIN_F32` | `native/include/scar_math_2e_core.inc` | Teto trust-region RMS (`0.25f`), `1×` em `scar_qw4_uscar_mint_from_cap_rows` (unificado C99+Metal+CUDA) |

### Estado 3 — Dívida DRY Aberta
- **0 itens.**
