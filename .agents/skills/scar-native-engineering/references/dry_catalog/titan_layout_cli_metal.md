# Catálogo DRY — Titan (Paper 2a) — `scar_model_layout.h` (`SCARFD10`, `HEAD_SCALARS`, CLI Treino) & `scar_titan_shaders.metal`

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `TITAN`** · **`77` Estado 1 + `19` Estado 2 = `96` símbolos (`0` Estado 3)**

### Estado 1 — Canônico Compartilhado (`>= 2` usos ativos)

| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `scar_head_scalar_update_bounds` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Limites `(lo, hi, lr_mult)` de atualização de `HEAD_SCALARS[0..15]` |
| `scar_head_scalar_step_f32` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Passo único sanitizado e clampado de atualização de `HEAD_SCALARS[idx]` (`scar_lean_cpu.c` + overlay `scar_b2b` + testes) |
| `scar_validate_and_clamp_exec_thresholds` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Validador/clamp único de limiares `F2`/`S1`/`S2`/`vacuum_kappa` |
| `scar_validate_exec_thresholds_strict` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Validador estrito fail-closed de limiares de execução (`test_c99_phase0.c` + overlay `scar_b2b`) |
| `scar_wy_bus_channel` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Mapeamento canônico `(g, s) -> canal` no barramento `d_bus` |
| `scar_wy_bus_channel_ex` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Wrapper C/C++/CUDA de `scar_core_wy_bus_channel_ex` (`M5.14b`) |
| `scar_wy_subspace_row_from_channel` | `native/include/ai/titan/scar_model_layout.h` | `C11/C++20/CUDA` | Oráculo exclusivo de teste `test_c99_phase0.c`, `0` chamadores de produção |
| `SCAR_P3D_MAX_WS_BYTES` | `native/include/ai/titan/scar_model_layout.h` | C/C++ | Teto canônico `4 MiB` do workspace disjunto de `PointScarFlow 3D` |
| `SCAR_MAX_MOS_EXPERTS` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Teto `65535u` de especialistas `MoS` por macro-ciclo |
| `SCAR_INIT_TAU_TRI_COMPASS` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Semente `0.55f` de `tau_base` para `TRI_COMPASS_E8` |
| `SCAR_INIT_TAU_POINT3D_VEL` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Semente `0.45f` de `tau_base` para `POINT3D_VEL_E8` |
| `SCAR_INIT_TAU_FLOW_COLLINEAR` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Semente `0.12f` de `tau_base` para novos ciclos colineares na expansão isométrica |
| `SCAR_INIT_TAU_MIX` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Semente `0.40f` de `tau_base` para mixers harmônicos `MIX_{W,F}_E8` |
| `SCAR_MOS_SEED_T0_KAPPA` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Horizonte `0.12f` de semente `T=0` de especialistas `MoS` |
| `SCAR_MOS_SEED_T0_GAMMA` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Ganho `0.25f` de semente `T=0` de especialistas `MoS` |
| `SCAR_MOS_EXPAND_DORMANT_KAPPA` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Horizonte `1.01f` dormente Zero-Shock na expansão isométrica `MoS` |
| `scar_mos_scaled_kappa_f32` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Horizonte `kappa` escalado por $0.50 / \sqrt{d_{\text{cond}}}$ evitando zona morta `4.7σ` no `MoS` |
| `SCAR_MOS_KG_GRAD_CLAMP` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Clamp `2.0f` de gradiente de `kappa`/`gamma` no `MoS` |
| `SCAR_MOS_EXPAND_FALLBACK_GAMMA` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Ganho fallback de expansão isométrica de especialistas `MoS` |
| `SCAR_MOS_WAKE_GAMMA_THRESH` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Limiar de despertar de especialista dormente `MoS` |
| `scar_encode_tau4` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Codificação harmônica 4D de fase $\tau$ em C/C++/CUDA |
| `scar_model_align64_dim` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Alinhamento de dimensões `[64, 65472]` múltiplo de 64 (imune a `UINT32_MAX` wrap) |
| `scar_model_default_d_key` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Dimensão associativa padrão `d_key` 64-alinhada a partir de `d_model` |
| `scar_model_qkv_rows` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Linhas de saída de `BUS_QKV_E8`: `align64(2*dk + db + G)` |
| `scar_model_flow_cond_cols` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Colunas de condicionamento de fluxo: `align64(d_partner + db + 4)` |
| `scar_default_ckpt_every` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Cadência Lei 10 de checkpoint/auto-grow (`>= 10` passos) |
| `SCAR_INIT_TAU_BUS_QKV` | `native/include/ai/titan/scar_model_layout.h` | `C11/C++20/CUDA` | Limiar inicial `0.85f` de cicatriz `BUS_QKV` |
| `SCAR_MSL_E8_LUT_H4_STRIDE` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | MSL | Stride coprimo `3u` de `s_lut_h4[256*3]` 0-ULP `half4` em `k_e8_fwht64_ternary_gemm` |
| `SCAR_MSL_MOS_CHUNK_SIMDS` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | MSL | Largura `8u` (`SCAR_GPU_1D_BLOCK_256 >> 5u`) do buffer `s_mos_chunk_g` de roteamento paralelo `MoS` |
| `SCAR_MSL_CAYLEY_UV_TILE_C` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | MSL | Largura `64u` do tile SRAM `U/V` (`2*24*64=3072 <= 4096`) em `s_cond_ab[4096]` no `k_cayley_mos_schur_strang_indirect` |
| `msl_unit_row_2e_generic` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | MSL | Template único de normalização `2^E` (`_tg` e `_dev`) |
| `msl_safe_state_cos_serial` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | MSL | Cosseno serial `2^E`-seguro em MSL |
| `msl_safe_state_dot_serial` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | MSL | Produto interno serial `2^E`-seguro em MSL |
| `msl_zero_preserving_sat_generic` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | MSL | Template único de saturação zero-preserving (`_tg` e `_dev`) |
| `msl_sanitize_state_unit_vec_dev` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | MSL | Sanitização condicional de estado unitário em device |
| `msl_apply_cap_gain_and_zmax_dev` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | MSL | Ganho adaptativo `cap_gain` (`m_8`) + `zmax` em device |
| `msl_goldenslice_project_generic` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | MSL | Template único de projeção `GoldenSlice` `I - U_lang^T U_lang` |
| `msl_frontend_wave_rep_morpheme_generic` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | MSL | Template único `ByteShockFrontEnd` 7-tap + `rep1..3` + morfema |
| `msl_reflex_score_and_surprise_generic` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | MSL | Template único de surpresa reflexa `Tsallis-1.5` (`V<=2048` SRAM e `V>2048` device, `2×`) |
| `msl_behrens_scharf_clean_qk_generic` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | MSL | Template único de limpeza oblíqua `Behrens–Scharf` em `Q/K` |
| `msl_proper_time_so2_rotate_block64_dev` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | MSL | Rotação planar `SO(2)` Block-64 de tempo próprio em device |
| `msl_tricompass_build_dev` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | MSL | Construtor único de entrada `Tri-Compass` + update `h_prev` |
| `msl_pack_flow_cond_dev` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | MSL | Empacotador único `[h_cond \| bus_p \| tau4? \| 0]` |
| `msl_biorth_chol_trsm_generic` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | MSL | Template único TRSM Cholesky biortogonal (`_tg` e `_dev`, `2×`) |
| `msl_scache_ring_biorth_readout_generic` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | MSL | Template único de leitura `SlidingRing + BiorthogonalDualWheel` (`SCache` e `Ghost-Jump`, `2×`) |
| `msl_schur_solve_tile` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | MSL | Template `<KTile>` solver Schur `2x2` simétrico compactado + fallback `2r x 2r` para `Cayley–Woodbury` |
| `msl_eval_uv_factor` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | MSL | Avaliador on-the-fly de fatores `(U, V)` base + `MoS` 2-bit |
| `msl_compute_uv_2e_scales_tg` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | MSL | Normalizador `2^E` de colunas geradoras `(U, V)` em MSL |
| `msl_simplex_head_mix_logits_generic` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | MSL | Misturador SIMD-group 3-âncoras `<ComputeWorldSup, HfPtr>` (`k_head_tsallis15_readout` + `k_gj_readout_step`) |
| `msl_e8_gemm_n_active` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | MSL | Contador único de linhas ativas por `tier_slot` compartilhado pelos 3 kernels GEMM `E8+Ternário` |
| `msl_e8_gemm_load_e8_lut_tg` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | MSL | Carga cooperativa da LUT canônica `E8` em `half4` SRAM (`stride=3`, `3×` em MSL: fundido + pré-estagiado) |
| `msl_e8_gemm_row_2e_prep` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | MSL | Preparador FTZ-imune `2^E` de linha sanitizando `NaN`/`±Inf` antes do `uint` bit-max |
| `msl_e8_gemm_fwht64_tile_tg` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | MSL | Template único `<EmitHalf>` `FWHT-64` por tile + normalização `2^E` por bloco-64 em `half2` |
| `msl_e8_gemm_a_tern_accum_tg` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | MSL | Template único `<ZPtr>` acumulador `A_tern @ s_xrot` (SRAM `s_ztern` + device `pre_ztern`, `3×` em MSL) |
| `msl_e8_gemm_b_tern_accum_tile` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | MSL | Epílogo único `B_tern @ s_ztern` compartilhado por GEMM fundido e consumidor pré-estagiado |
| `msl_unit64_simd_pair` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | MSL | Normalização `unit_2e` 64-dim em 1 SIMD group (`0 B` SRAM, extreme-safe, `5×` em `SCache MH` / `inner WY` / `Ghost-Jump`) |
| `SCAR_SFIELD_BUS_CAPS_TAG` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Bit 31 `0x80000000u` marcador de capacidades `ring_len`/`biorth_slots` em `HEAD_SCALARS` `SCARFD10` |
| `SCAR_SFIELD_MAX_RING_LEN` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Limite canônico `0x7FFFu` (`32767u`) de `ring_len` em `.sfield.scar v10 (SCARFD10)` e CLI |
| `SCAR_SFIELD_MAX_BIORTH_SLOTS` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Limite canônico `0xFFFFu` (`65535u`) de `biorth_slots` em `.sfield.scar v10 (SCARFD10)` e CLI |
| `SCAR_SFIELD_DEFAULT_RING_LEN` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Padrão canônico `16u` de `ring_len` Titan em `.sfield.scar v10 (SCARFD10)` |
| `SCAR_SFIELD_DEFAULT_BIORTH_SLOTS` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Padrão canônico `16u` de `biorth_slots` Titan em `.sfield.scar v10 (SCARFD10)` |
| `SCAR_SFIELD_DEFAULT_BIORTH_BUCKETS` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Padrão canônico `4u` de `biorth_buckets` Titan em `.sfield.scar v10 (SCARFD10)` |
| `scar_pack_sfield_bus_caps` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Empacotador de capacidades `ring_len`/`biorth_slots` em `HEAD_SCALARS` `SCARFD10` |
| `scar_unpack_sfield_bus_caps` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Desempacotador de capacidades `ring_len`/`biorth_slots` em `HEAD_SCALARS` `SCARFD10` |
| `scar_validate_biorth_buckets` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Validador único fail-closed de geometria `(biorth_slots, biorth_buckets)` em `scar_model_layout.h` |
| `scar_validate_sfield_bus_caps` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Validador/canonicalizador único fail-closed de `(ring_len, biorth_slots, biorth_buckets)` `SCARFD10` (`scar_titan_ops.c` + `scar_sfield_v9.c` + overlay `scar_b2b`) |
| `scar_pack_sfield_biorth_buckets` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Empacotador de `biorth_buckets` (`SCAR_SFIELD_BUS_CAPS_TAG \| bb`) em `SCAR_LID_OUT_BUS_ANCHORS.rank` `SCARFD10` (`scar_sfield_v9.c` + overlay `scar_b2b`) |
| `scar_unpack_sfield_biorth_buckets` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Desempacotador e validador fail-closed Lei 1 de `biorth_buckets` em `SCAR_LID_OUT_BUS_ANCHORS.rank` `SCARFD10` |
| `scar_unpack_sfield_scache_caps` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Desempacotador/validador único fail-closed de `(ring_len, biorth_slots, biorth_buckets)` `SCARFD10` (`scar_titan_ops.c` + `scar_sfield_v9.c`) |
| `scar_sfield_v9_is_primary_e8_lid` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Predicado de camada `E8` primária obrigatória com `rank >= 1` |
| `scar_canonical_eval_run_backend` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Executor unificado de avaliação canônica `L_FY` + `SCache` $\mathcal{O}(1)$ (`AGENTS.md §4.3`) |
| `scar_cli_cosine_lr_scale` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Resfriamento cosseno determinístico (Zero-Gaussiana) |
| `scar_cli_warmup_cosine_lr_scale` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Warmup linear determinístico + resfriamento cosseno (Zero-Gaussiana) |
| `scar_cli_default_ckpt_every` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Wrapper CLI sobre `scar_default_ckpt_every` (`>= 10` passos) |
| `scar_cli_should_update_best_cap` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Predicado único de atualização do par `.best` (`loss_tsallis_cap >= 0`) |
| `scar_cli_derive_best_sfield_path` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Derivação `<stem>.sfield.scar -> <stem>.best.sfield.scar` |
| `scar_cli_derive_best_uscar_path` | `native/include/ai/titan/scar_model_layout.h` | C/C++/CUDA | Derivação `<stem>.uscar -> <stem>.best.uscar` |

### Estado 2 — Uso Único em Header/Shader Compartilhado (`<= 1` consumidor ativo)

| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `scar_head_scalar_default_v9` | `native/include/ai/titan/scar_model_layout.h` | `1×` em `scar_sfield_v9.c`; promover no 2º construtor `SCARFD10` |
| `SCAR_TAU_UPDATE_LO_CUDA` | `native/include/ai/titan/scar_model_layout.h` | `-4.0f`, overlay `scar_b2b` |
| `SCAR_TAU_UPDATE_HI_CUDA` | `native/include/ai/titan/scar_model_layout.h` | `4.0f`, overlay `scar_b2b` |
| `SCAR_INIT_TAU_FLOW` | `native/include/ai/titan/scar_model_layout.h` | `0.50f`, `1×` em `scar_sfield_v9.c` |
| `SCAR_MOS_KG_GAMMA_UPD_LO` | `native/include/ai/titan/scar_model_layout.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_MOS_KG_KAPPA_LR_MULT` | `native/include/ai/titan/scar_model_layout.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_MOS_KG_GAMMA_LR_MULT` | `native/include/ai/titan/scar_model_layout.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_TAU_ZERO_DEADZONE` | `native/include/ai/titan/scar_model_layout.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_GAMMA_UPDATE_ABS_MAX` | `native/include/ai/titan/scar_model_layout.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_MOS_KG_KAPPA_UPD_LO` | `native/include/ai/titan/scar_model_layout.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_MOS_KG_KAPPA_UPD_HI` | `native/include/ai/titan/scar_model_layout.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_MOS_KG_GAMMA_UPD_HI` | `native/include/ai/titan/scar_model_layout.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_TAU_SHELL_ABS_MAX` | `native/include/ai/titan/scar_model_layout.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_TAU_SADDLE_PROBE_EPS` | `native/include/ai/titan/scar_model_layout.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `msl_solve_rxr` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | Template `<KTile>` solver linear `r x r` com guarda NaN em threadgroup, `1×` em `msl_schur_solve_tile` |
| `MslGhostPenalizedView` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | View indexável para bisseção unificada `msl_tsallis15_bisect_tau_generic` em `msl_tg_ghost_select_qmc_penalized_u32` |
| `msl_tg_ghost_select_qmc_penalized_u32` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | `1×` em `k_gj_readout_step` |
| `msl_tsallis15_prob_at_generic` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | `1×` em `msl_reflex_score_and_surprise_generic` |
| `msl_e8_octad4_dot_h4` | `native/src/ai/titan/metal/scar_titan_shaders.metal` | FMA `half4` por octade com promoção imediata `float4`, `1×` em `k_e8_fwht64_ternary_gemm_pre` |

### Estado 3 — Dívida DRY Aberta

- **0 itens.**
