# Categoria C2a — `SCache MH` BiorthogonalDualWheel, `knorm`, `Online RRR`, `Score Precomp` & `W_fast`

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `C2a`** · **`111` Estado 1 + `17` Estado 2 = `128` símbolos (`0` Estado 3)**

## Categoria C2a — `SCache MH` BiorthogonalDualWheel, `knorm`, `Online RRR`, `Score Precomp` & `W_fast`

### Estado 1 — Canônico Compartilhado (Reuso Obrigatório, Zero Bypass)
| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `scar_core_so2_inv_freq_base_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Frequência inversa planar `SO(2)` parametrizada em `base_freq` (`scar_core_proper_time_inv_freq_f32` + `scar_qw4_engine_cpu.c` + `scar_infer_shaders.metal`) |
| `scar_core_qw4_so2_eff_dim` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Dimensão efetiva par `min(cfg_so2_dim, head_dim) & ~1u` de fase planar `SO(2)` em `SCache MH` (C99 + Metal MSL + testes) |
| `SCAR_QW4_SO2_BASE_FREQ_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Base de frequência `1.0e7f` padrão Qwen4 `SO(2)` (`scar_qw4_engine.h` + `test_metal_phase1.mm`) |
| `SCAR_QW4_SCACHE_RING_BETA_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Escala de curvatura `0.5f` do `SlidingRing` `Tsallis-1.5` (`scar_qw4_engine.h` + `scar_infer_shaders.metal` + `scar_qw4_infer.c`) |
| `SCAR_QW4_SCACHE_RING_BETA_MAX_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto fail-closed `4.0f` de `scache_ring_beta` (`scar_qw4_engine.h` + `scar_qw4_infer.c`) |
| `SCAR_QW4_BIORTH_DEDUP_COS_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limiar `0.985f` de deduplicação não-corruptiva per-head no `BiorthogonalDualWheel` (`C99` + `MSL` + `CUDA`, Wave 2E-2/2G-2) |
| `SCAR_QW4_BIORTH_DEDUP_VCOS_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limiar cosseno de valor `0.95f` para dedup guardado por valor no Biorth (`C99` + `MSL` + `CUDA`, Wave 2G-2) |
| `SCAR_QW4_MIN_BIORTH_SLOTS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso canônico `4u` de slots da roda dupla biortogonal Qw4 (`scar_qw4_engine.h` + `scar_qw4_infer.c` + testes) |
| `SCAR_QW4_MAX_SINK_LEN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto canônico `8u` de attention sinks fixados na Wave L1 (`scar_qw4_engine.h` + `scar_infer_shaders.metal` + `scar_qw4_infer.c`) |
| `SCAR_QW4_MAX_JOINT_SLOTS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `10248u` (`2048+8+8192`) do simplex conjunto competitivo `Tsallis-1.5` (`scar_qw4_engine_cpu.c` + `scar_infer_shaders.metal` + `scar_qw4_cuda.cu`, Wave 2H-2) |
| `SCAR_QW4_MAX_BIORTH_TOTAL_SLOTS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto total `8192u` de slots Biorth agregados entre `<= 128` baldes (`scar_math_2e_core.inc` + `C99` + `MSL` + `CUDA`, Wave 2H-2) |
| `SCAR_QW4_MAX_BIORTH_BUCKET_SLOTS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `256u` por balde Biorth mantendo `6b <= 8 KiB` (`scar_math_2e_core.inc` + `MSL` + `CUDA`, Wave 2D-3/2H-1) |
| `SCAR_QW4_MAX_BIORTH_BUCKETS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `128u` baldes ortogonais Walsh–Rademacher `H_8` completos (`C99` + `MSL` + `CUDA` + `tool_common.h`, Wave 2H-2) |
| `SCAR_QW4_BIORTH_SAL_CAP_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `1.50f` de saliência estrutural `Biorth` Wave L1 (`scar_math_2e_core.inc` + `scar_qw4_containers.c` + `test_c99_phase0.c`) |
| `SCAR_QW4_BIORTH_RECALL_BOOST_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Reforço suave `0.01f` em hit de recall `Biorth` (`scar_core_qw4_biorth_recall_boost_f32` + Gate 30, Wave 2E-2) |
| `SCAR_QW4_BIORTH_RECALL_CAP_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto anti-freeze `1.40f` de reforço por recall (`scar_core_qw4_biorth_recall_boost_f32` + Gates 30/37, Wave 2G-2) |
| `SCAR_QW4_BIORTH_AGE_FLOOR_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso não-apodrecente `0.85f` do fator racional de idade (`scar_core_qw4_biorth_age_factor_f32` + Gate 29/37, Wave 2G-2) |
| `scar_core_qw4_biorth_recall_boost_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Reforço Law-7 fail-closed de saliência em hit de recall `Biorth` (`C99` + `Metal MSL` + `CUDA` + Gate 30, Step 2C) |
| `SCAR_QW4_RING_ATTN_MIN_AGE` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Idade mínima `16u` no `SlidingRing` para acumular atenção `Q15` não-local (`scar_qw4_engine_cpu.c` + `scar_infer_shaders.metal`) |
| `SCAR_QW4_Q15_BASE_SCALE_U32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Escala inteira base `32768u` (`Q15`) para acumulação determinística de atenção |
| `SCAR_QW4_STATE_MAX_ATTN_Q15` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto saturante `1u << 30` de atenção Q15 anti-wrap (`scar_qw4_containers.c` + `MSL` + `CUDA` + Gate 31, Wave 2D-0) |
| `scar_core_qw4_q15_unit_u32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Quantum inteiro `Q15` overflow-safe por razão `gqa_rep` (`C99` + `Metal MSL` + testes) |
| `scar_core_qw4_prob_to_q15_u32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Conversor determinístico `NaN`-safe `p -> Q15` (`C99` + `Metal MSL` + testes) |
| `scar_core_qw4_q15_sat_add_u32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Soma Q15 saturada overflow-free `<= 1u << 30`, comutativa/associativa (`C99` + `MSL` + `CUDA` + Gate 31, Wave 2D-0) |
| `scar_core_qw4_attn_sat_sal_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Saliência racional $C^1$ saturada pela atenção não-local `Q15` em `[0.80, 1.35]` (`C99` + `Metal MSL` + testes) |
| `scar_core_qw4_biorth_base_sal_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Saliência base geométrica combinando `s_attn` e surpresa WY `surp` (`C99` + `Metal MSL` + testes) |
| `scar_core_qw4_biorth_sal_ema_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | EMA canônico de saliência `BiorthogonalDualWheel` (`C99` + `MSL` + `CUDA`, Step 2B) |
| `scar_core_qw4_biorth_age_factor_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Fator de idade racional $C^1$ não-apodrecente em `(0.85, 1.00]` parametrizado por `sal_decay` (`C99` + `MSL` + `CUDA` + testes, Wave 2G-2) |
| `scar_core_qw4_loo_uniqueness_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Unicidade ortogonal exata ridge Behrens–Scharf LOO `1 / sqrt((G+lambda I)^-1_mm)` em `[0, 1]` (`C99` + `Metal MSL` + testes) |
| `scar_core_qw4_biorth_cand_score_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Pontuador de admissão por energia ortogonal quadrática `r_perp^2 * s_eff` (`C99` + `MSL` + `CUDA` + Gate 37, Wave 2E-2) |
| `scar_core_qw4_biorth_slot_score_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Pontuador de evicção Behrens–Scharf `((u_loo * bsal) * u_loo) * age_f` FTZ/overflow-safe (`C99` + `MSL` + `CUDA` + Gate 37, Wave 2E-2) |
| `scar_core_qw4_wfast_gate_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Portão complementar epistêmico quadrático `0.08 * (1 - p_max)^2` de `W_fast` (`C99` + `Metal MSL` + `CUDA` + testes, Wave 2H-2) |
| `SCAR_QW4_WFAST_LR_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Taxa fixa `0.25f` de atualização `W_fast` em `SCache MH` (`C99` + `MSL` + `CUDA`, Step 2B) |
| `scar_core_qw4_biorth_ridge_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Ridge adaptativo de Gram Cholesky (`5e-3f` quando `bcnt > hd`, else `1e-3f`; `C99` + `Metal MSL` + testes) |
| `SCAR_QW4_BIORTH_WOODBURY_REFRESH_PERIOD` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Período `64u` de refresh Cholesky anti-drift de `G_inv` (`MSL` + `CUDA`, Step 2B) |
| `scar_core_qw4_biorth_woodbury_alpha_ok_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Predicado canônico fail-closed do denominador de Schur `alpha >= 0.25 * lam` (`Metal MSL` + `test_metal_phase1.mm`) |
| `scar_core_qw4_biorth_woodbury_diag_ok_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Predicado canônico fail-closed da diagonal `(G_inv)_{ii} in (0, 1.25 / lam]` (`Metal MSL` + `CUDA` + `test_metal_phase1.mm`) |
| `scar_core_qw4_biorth_woodbury_offdiag_ok_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Predicado canônico fail-closed Cauchy–Schwarz SPD `\|(G_inv)_{ij}\| <= 1.25 / lam` (`C99` + `Metal MSL` + `CUDA` + `test_metal_phase1.mm`) |
| `scar_core_qw4_biorth_proj_sq_ok_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Predicado canônico fail-closed `g^T G^{-1} g ∈ [-1e-4, 1.01]` em chaves unitárias (`C99` + `Metal MSL` + `CUDA` + Gate 37, Wave 2H-1) |
| `SCAR_QW4_BIORTH_WOODBURY_DIAG_MAX_RATIO_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Fator de margem `1.25f` sobre `1/lam` nos predicados SPD de Woodbury (`scar_core_qw4_biorth_woodbury_{diag,offdiag}_ok_f32`) |
| `scar_core_qw4_biorth_dd_is_normal_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Predicado canônico Law-7 `[2^-24, 1e6] U {0}` para caminho rápido 48-bit DD (`Metal MSL` + `test_metal_phase1.mm`) |
| `SCAR_QW4_BIORTH_KNORM_EXP_BIAS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Bias `256u` do expoente 9-bit empacotado em `sc_biorth_knorm` (`pack`/`unpack`, Wave 2H-1) |
| `scar_core_qw4_knorm_pack_u32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Empacotador 0.0-ULP 32-bit `(nm, ne) -> uint32_t` de `||k_rot||_2` em `sc_biorth_knorm` (`C99` + `MSL` + `CUDA` + Gates 37/27aa, Wave 2H-1) |
| `scar_core_qw4_knorm_unpack_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Desempacotador branchless 32-bit `uint32_t -> (km, ke)` Law-7 exato (`C99` + `MSL` + `CUDA` + Gates 37/27o, Wave 2H-1) |
| `scar_core_qw4_knorm_valid_u32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Validador fail-closed de expoente `eb ∈ [108, 392]` em `SCARQW4S v2 \| BIORTH_SLIM` (`scar_qw4_containers.c` + Gates 37/27o, Wave 2H-1) |
| `scar_core_qw4_biorth_all_full` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Predicado $\mathcal{O}(1)$ `kb <= 1 \|\| bcnt == kb * b_sub` dispensando mapeamento de baldes (`MSL` + `CUDA` + Gate 37, Wave 2H-1) |
| `scar_core_qw4_biorth_geom_valid` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Validador único `kb ∈ {1,2,4,8,16,32}` + `biorth_slots % kb == 0` + `b_sub ∈ [4,256]` (`scar_qw4_{engine,internal}.h` + `scar_qw4_{containers,agent}.c`, Wave 2G-2) |
| `scar_core_qw4_biorth_buckets_valid` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Predicado único potência de 2 em `[1, SCAR_QW4_MAX_BIORTH_BUCKETS]` (`scar_math_2e_core.inc` + `scar_qw4_tool_common.h`, Wave 2G-2) |
| `scar_core_qw4_walsh_mask8_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Paridade determinística 8-bit `mask8 -> ±1.0f` compartilhada pelos 5 caracteres `H_8` `walsh_sign0..4` (Wave 2G-2) |
| `scar_core_qw4_walsh_sign0_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | 1º caráter Walsh–Rademacher `H_8` (`+1/-1`) para particionamento de balde Biorth (`C99` + `MSL` + `CUDA` + Gate 34, Wave 2D-3) |
| `scar_core_qw4_walsh_sign1_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | 2º caráter Walsh–Rademacher `H_8` para particionamento multi-balde Biorth (`C99` + `MSL` + `CUDA` + Gate 34, Wave 2D-3) |
| `scar_core_qw4_walsh_sign2_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | 3º caráter Walsh–Rademacher `H_8` (`0xFF`) ortogonal (`scar_core_qw4_biorth_route_bucket_f32` + Gate 37, Wave 2E-2/2G-2) |
| `scar_core_qw4_walsh_sign3_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | 4º caráter Walsh–Rademacher `H_8` (`0x33`) ortogonal para `kb ∈ {16, 32}` (`scar_core_qw4_biorth_route_bucket_f32` + Gate 37, Wave 2G-2) |
| `scar_core_qw4_walsh_sign4_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | 5º caráter Walsh–Rademacher `H_8` (`0x66`) ortogonal para `kb >= 32` (`scar_core_qw4_biorth_route_bucket_f32` + Gate 37, Wave 2G-2) |
| `scar_core_qw4_walsh_sign5_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | 6º caráter Walsh–Rademacher `H_8` (`0x11`) ortogonal para `kb >= 64` (`scar_core_qw4_biorth_route_bucket_f32` + Gate 37, Wave 2H-2) |
| `scar_core_qw4_walsh_sign6_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | 7º caráter Walsh–Rademacher `H_8` (`0x44`) ortogonal completando todos os `128` baldes `H_8` (`scar_core_qw4_biorth_route_bucket_f32` + Gate 37, Wave 2H-2) |
| `scar_core_qw4_biorth_bucket_from_proj` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Mapeador determinístico `(p0..p6, kb) -> bk` sem PRNG para `kb ∈ {1..128}` (`C99` + `MSL` + `CUDA` + Gates 34/37, Wave 2H-2) |
| `scar_core_qw4_biorth_route_bucket_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Roteador único `H_8` completo 7-caracteres para `kb <= 128` (`C99` + `MSL` + `CUDA` + Gate 37, Wave 2H-2) |
| `scar_core_qw4_map_biorth_slot_pref` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Busca binária $\mathcal{O}(\log_2 k_b)$ compartilhada sobre prefix-sum `bpref[kb+1]` para mapeamento linear -> `(bk, m_loc)` (`MSL` + `CUDA`, Wave 2H-2) |
| `scar_core_qw4_vec_cos_2e_f32_f16` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Cosseno `2^E` Law-7 FTZ/overflow-imune entre vetor FP32 e `BIORTH_FP16` (`C99` + `MSL` + `CUDA`, Wave 2H-2) |
| `SCAR_QW4_SC_CTRL_BIORTH_FP16` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Bit `0x08u` de `bank_ctrl_flags` habilitando `BIORTH_FP16` (`MSL` + `Metal` + `CUDA` + Gate 27ab, Wave 2H-2) |
| `SCAR_QW4_SC_CTRL_CHUNK_BIT` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Bit `0x01000000u` (bit 24) de `bank_ctrl_flags` habilitando `SCache` chunked paralelo `T_chunk <= 64` (`Metal` + `MSL` + Gate 27ab/27ac, Wave 2H-2/2I-1) |
| `scar_core_qw4_bank_ctrl_biorth_fp16` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Extrator `biorth_fp16` de `bank_ctrl_flags` (`MSL 6b/6p/6c/6c_chunk` + `CUDA`, Wave 2H-2) |
| `scar_core_qw4_sc_pre_ctrl_chunk` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Extrator `chunk_en` de `bank_ctrl_flags` (`MSL 6a/6b`, Wave 2H-2) |
| `scar_core_qw4_biorth_knorm_words` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Contagem de words `uint32` do buffer `sc_biorth_knorm` (+ `bkvexp` co-localizado sob `BIORTH_FP16`; `scar_qw4_internal.h` + `CUDA` + Gate 27ab, Wave 2H-2) |
| `scar_core_qw4_biorth_bkvexp_off` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset em words `uint32` de `bkvexp` co-localizado dentro de `sc_biorth_knorm` (`Metal` + `MSL` + `CUDA` + Gate 27ab, Wave 2H-2) |
| `scar_core_qw4_work_sc_dl_off` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset único em floats do scratch `d_L` de Cholesky dentro de `d_work_sc` (`scar_math_2e_core.inc` + `scar_qw4_internal.h` + `MSL`, Wave 2H-2) |
| `scar_core_qw4_work_sc_chunk_rec_floats` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Stride único `2*kv_out + 3*n_kv + 1` de registro chunk `6a -> 6b` incluindo `evict_step` (`scar_qw4_internal.h` + `MSL` + Gate 27ab, Wave 2H-2) |
| `scar_core_qw4_work_sc_chunk_off` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset único em floats do stash chunk `6a -> 6b` em `d_work_sc` (`MSL 6a/6b` + Gate 27ab, Wave 2H-2) |
| `SCAR_QW4_USCAR_DRAIN_KAPPA_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limiar cosseno seletivo `0.60f` para drain automático `Biorth -> .uscar v2` (`scar_qw4_containers.c` + Gate 37, Wave 2H-2) |
| `SCAR_QW4_STATE_FLAG_BIORTH_FP16` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Bit `0x0020u` de `SCARQW4S v2` sinalizando `BIORTH_FP16` com payload `sc_bkvexp` Law-1 validado (`scar_qw4_containers.c` + `scar_qw4_internal.h` + Gate 37, Wave 2H-2) |
| `scar_core_f32_amax_exp_from_bits` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Extrator de expoente `2^E` de `amax` por bits IEEE-754 subnormal-safe (`ring_fp16_exp` + `vec_cos_2e`, Wave 2G-2) |
| `scar_core_qw4_vec_cos_2e_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Cosseno `2^E` Law-7 FTZ/overflow-imune para dedup guardado por valor (`C99` + `MSL` + `CUDA` + Gate 37, Wave 2G-2) |
| `SCAR_QW4_USCAR_INJ_SCALE_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Escala de injeção `.uscar v2` (`0.5f`) compartilhada entre C99 e Metal (`k_qw4_elem_op` `mode==5u`, Wave D1) |
| `SCAR_QW4_USCAR_TARGET_GAIN_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto trust-region RMS (`0.25f`) de alvos causais `remember_tokens` (C99 + Metal, Wave D1) |
| `SCAR_QW4_USCAR_REMEMBER_KAPPA_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limiar cosseno padrão (`0.25f`) de cartuchos Online RRR (`scar_qw4_agent.c` + C99 + Metal, Wave D1) |
| `SCAR_QW4_USCAR_RIDGE_LAMBDA_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Regularização ridge padrão (`0.05f`) de cartuchos Online RRR (`scar_qw4_agent.c` + C99 + Metal, Wave D1) |
| `SCAR_QW4_USCAR_MAX_OBS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `64u` de observações Online RRR garantindo caminho Dual Thin-QR `< 3 ms` (C99 + Metal, Wave D1) |
| `SCAR_QW4_USCAR_DEFAULT_RANK` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Posto padrão `8u` de cartuchos `.uscar v2` (`scar_qw4_agent.c` + `tool_common.h` + C99 + Metal, Wave D1) |
| `SCAR_QW4_SC_USCAR_BIT_QUERY` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Bit `1u` de `ScarGpuQw4ScacheParams.has_uscar` habilitando cálculo `qu_D` (MSL + Metal, Wave D1) |
| `SCAR_QW4_SC_USCAR_BIT_DRAIN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Bit `2u` de `ScarGpuQw4ScacheParams.has_uscar` habilitando gravação Zero-Sync de evicções Biorth (MSL + Metal, Wave D1) |
| `SCAR_QW4_RRR_DRAIN_RING_CAP` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Capacidade saturante por cabeça KV (`256u`) do anel de drain `Biorth -> .uscar v2` (`C99` + `MSL` + `CUDA` + `scar_qw4_internal.h`, Wave 2E-2) |
| `SCAR_QW4_RRR_DRAIN_MIN_BATCH` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Lote mínimo padrão (`8u`) para disparo de drain Online RRR (`C99` + `Metal` + `serve` + `infer`, Wave D1/2E-2) |
| `SCAR_QW4_RRR_DRAIN_RING_HASHES` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Número de hashes rotativos (`64u`) do anel de drain automático (`C99` + `Metal` + `CUDA` + testes, Wave 2E-2) |
| `SCAR_QW4_RRR_DRAIN_HASH_BASE` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Base reservada `0x5252524452414940ULL` de cartuchos auto-RRR (`C99` + `Metal` + `CUDA` + `scar_qw4_agent.c` + testes, Wave D1) |
| `SCAR_QW4_RRR_DRAIN_HASH_MASK` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Máscara `0xFFFFFFFFFFFFFFC0ULL` (`[BASE..BASE+63]`) de proteção do namespace reservado auto-RRR (`scar_qw4_agent.c` + testes, Wave 2E-2) |
| `SCAR_QW4_RRR_DRAIN_WINDOW_OBS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Tamanho de janela temporal coerente `16u` obs para cartuchos rank-8 em `scar_qw4_drain_biorth_ring_to_uscar` (`scar_qw4_containers.c` + Gate 37, Wave 2E-2) |
| `SCAR_QW4_RRR_DRAIN_MAX_WINDOWS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `8u` janelas temporais por chamada de drain (`scar_qw4_containers.c` + Gate 37, Wave 2E-2) |
| `SCAR_QW4_AUTO_RRR_PREFILL_STRIDE` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Passo canônico `2048u` tokens de drain `--auto-rrr` entre chunks de prefill (`scar_qw4_infer.c` + Gate 37, Wave 2E-2) |
| `scar_core_qw4_uscar_anchor_sc_ord` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Camada âncora canônica a `3/4` de profundidade (`(3*(N-1))/4`, C99 + Metal, Wave D1) |
| `UScarStatsV2` | `native/include/scar_api.h` | C11 / C++20 | Struct de estatísticas Law-1 verificadas de store `.uscar v2` (`scar_uscar_v2.c` + C99 + Metal + `serve` + testes, Wave D1) |
| `uscar_v2_get_stats` | `native/include/scar_api.h` | C11 / C++20 | Consulta fail-closed de `UScarStatsV2` + `state_fp` (`scar_uscar_v2.c` + C99 + Metal + testes, Wave D1) |
| `scar_qw4_build_causal_fact_targets_f32` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Síntese causal de alvos por média-sufixo linear + teto RMS trust-region (`scar_qw4_containers.c` + C99 + Metal + testes, Wave D1) |
| `scar_qw4_gqa_lift_kv_to_d_f32` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Elevação adjunta GQA `(k_ev, v_ev) -> (q_D, y_D)` normalizada `2^E` (`scar_qw4_containers.c` + Gate 30, Wave D1) |
| `SCAR_QW4_USCAR_REMEMBER_MAX_TOKENS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `1024u` de tokens em `remember_tokens` (C99 + Metal + `serve`, Wave D1) |
| `scar_core_qw4_rrr_drain_rec_floats` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Stride único `2*hd + 2` de registro do anel drain Biorth (C99 + Metal + MSL, Wave D1) |
| `scar_core_qw4_uscar_cap_row_floats` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Stride único `2*D + 4` de linha de captura Online RRR (Metal + MSL, Wave D1) |
| `scar_qw4_drain_biorth_ring_to_uscar` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Helper único de drain Biorth -> `.uscar v2` + proteção full-store (`scar_qw4_containers.c` + C99 + Metal + CUDA, Wave D1/2B) |
| `SCAR_QW4_SC_PRE_BLK` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Tamanho de bloco `64u` tokens do pré-cálculo GQA-8 SGM de scores SCache (`scar_qw4_metal.mm` + `MSL` + Gate 27z/27ac, Wave 2G-1/2H-1/2I-1) |
| `SCAR_QW4_SC_PRE_SGM_K_TILE` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Largura de tile `32u` chaves de `k_qw4_scache_score_precomp` GQA-8 SGM (`Metal` + `MSL`, Wave 2H-1) |
| `SCAR_QW4_SC_RECALL_FAST_CANDS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Capacidade SRAM `64u` do tile de compactação de candidatos e acumulação V em `k_qw4_scache_mh_recall` (`MSL`, Wave 2H-1) |
| `scar_core_qw4_pack_sc_pre_ctrl` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Empacotador `(pre_en, sub_b_or_tblk)` nos bits `[16..23]` de `bank_ctrl_flags` (`scar_qw4_metal.mm` + Gate 27z/27aa/27ac, Wave 2G-1/2H-1/2I-1) |
| `scar_core_qw4_sc_pre_ctrl_en` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Extrator `pre_en` dos bits superiores de `bank_ctrl_flags` (`MSL 6a/6b/6c`, Wave 2G-1) |
| `scar_core_qw4_sc_pre_ctrl_sub_b` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Extrator `sub_b`/`t_blk` de `bank_ctrl_flags` (`MSL precomp/6c`, Wave 2G-1) |
| `scar_core_qw4_sc_dirty_ring_words` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Contagem de words `uint32` do bitset dirty de slots físicos Ring (`scar_math_2e_core.inc` + `MSL 6b/6c`, Wave 2G-1) |
| `scar_core_qw4_sc_dirty_biorth_words` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Contagem de words `uint32` por cabeça KV do bitset dirty Biorth (`scar_math_2e_core.inc` + `MSL 6b/6c`, Wave 2G-1) |
| `scar_core_qw4_sc_dirty_log_words` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Tamanho total em words `uint32` do bitset dirty `Ring + n_kv*Biorth` (`Metal` + `MSL`, Wave 2G-1) |
| `scar_core_qw4_dn_v_tile` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Geometria única `V_TILE` (`8/4/vd`) de `k_qw4_deltanet_recur_batch` compartilhada entre `Metal` e Gate `27z` (Wave 2G-1) |
| `scar_core_qw4_chunk_meta_pack_u32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Empacotador único de metadado `valid|bucket` de handoff `6a -> 6b` em `chunk_stash` (`MSL 6a` + Gate 37A + Gate 27ab-3, Wave 2H-2) |
| `scar_core_qw4_chunk_meta_valid` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Extrator único de bit `valid` de metadado `chunk_stash` (`MSL 6b` + Gate 37A, Wave 2H-2) |
| `scar_core_qw4_chunk_meta_bucket` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Extrator único de índice de bucket `[0..127]` de metadado `chunk_stash` (`MSL 6b` + Gate 37A, Wave 2H-2) |

### Estado 2 — Uso Único (`<= 1` uso direto ou `1` TU local, Alvo de Promoção Definido)
| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `SCAR_QW4_BIORTH_SPAN_MOM_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (momento causal FIR `0.65f` calibrado para horizonte longo, `1×` em `scar_core_qw4_biorth_sal_ema_f32` + Gate 37, Wave 2H-2) |
| `SCAR_QW4_MAX_CHUNK_JOINT_SLOTS` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`10312u` = `SCAR_QW4_MAX_JOINT_SLOTS + 64u`, `1×` em `k_qw4_scache_mh_recall_chunk`, Wave 2H-2/2I-1) |
| `SCAR_QW4_SC_CTRL_HAS_Q_GATE` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (bit `0x10u` de `bank_ctrl_flags` para `q_stride` em `6c_chunk`, Wave 2H-2) |
| `scar_core_qw4_bank_ctrl_has_q_gate` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (extrator `has_q_gate` de `bank_ctrl_flags`, `1×` em `k_qw4_scache_mh_recall_chunk`, Wave 2H-2) |
| `SCAR_QW4_BIORTH_AGE_SPAN_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`1.0f - SCAR_QW4_BIORTH_AGE_FLOOR_F32 = 0.15f`, `1×` em `scar_core_qw4_biorth_age_factor_f32`, Wave 2G-2) |
| `SCAR_QW4_WF_UNCERT_GAIN_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`0.08f`, `1×` em `scar_core_qw4_wfast_gate_f32`) |
| `SCAR_QW4_BIORTH_WOODBURY_ALPHA_MIN_RATIO_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`0.25f`, `1×` em `scar_core_qw4_biorth_woodbury_alpha_ok_f32`) |
| `SCAR_QW4_BIORTH_DD_ABS_MAX_BITS` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`0x49742400u` = `1e6f`, `1×` em `scar_core_qw4_biorth_dd_is_normal_f32`) |
| `SCAR_QW4_BIORTH_KNORM_EB_MIN` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`108u` = `e=-148`, `1×` em `scar_core_qw4_knorm_valid_u32`, Wave 2H-1) |
| `SCAR_QW4_BIORTH_KNORM_EB_MAX` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`392u` = `e=+136`, `1×` em `scar_core_qw4_knorm_valid_u32`, Wave 2H-1) |
| `SCAR_QW4_RRR_DRAIN_REC_META_FLOATS` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`2u`, `1×` em `scar_core_qw4_rrr_drain_rec_floats`, Wave D1) |
| `SCAR_QW4_USCAR_CAP_ROW_PAD_FLOATS` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`4u`, `1×` em `scar_core_qw4_uscar_cap_row_floats`, Wave D1) |
| `SCAR_QW4_USCAR_DRAIN_GAIN_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (`0.20f`, `1×` em `scar_qw4_drain_biorth_ring_to_uscar`, Wave D1) |
| `SCAR_QW4_DEFAULT_CLI_BIORTH_SLOTS` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (padrão CLI `256u`, Wave 2D-0) |
| `SCAR_QW4_SC_CTRL_PRE_EN_BIT` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (bit `0x00010000u` de `bank_ctrl_flags` para `pre_en`, Wave 2G-1) |
| `SCAR_QW4_SC_CTRL_PRE_SUB_SHIFT` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (shift `17u` de `sub_b`/`t_blk` em `bank_ctrl_flags`, Wave 2G-1) |
| `SCAR_QW4_SC_CTRL_PRE_SUB_MASK` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (máscara 7-bit `0x7Fu` de `sub_b`/`t_blk` em `[0..127]` em `bank_ctrl_flags`, Wave 2G-1/2I-1) |

### Estado 3 — Dívida DRY Aberta
- **0 itens.**
