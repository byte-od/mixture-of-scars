# Categoria E3 — `scar_metal_loader.h` & Helpers `Apple Metal MSL` (`scar_{codec,titan,qw4}_shaders.metal`)

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `E3`** · **`175` Estado 1 + `19` Estado 2 = `194` símbolos (`0` Estado 3)**

## Categoria E3 — `scar_metal_loader.h` & Helpers `Apple Metal MSL` (`scar_{codec,titan,qw4}_shaders.metal`)

### Estado 1 — Canônico Compartilhado (Reuso Obrigatório, Zero Bypass)
| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `scar_metal_load_library_domain` | `native/src/metal/scar_metal_loader.h` | ObjC++ | Carregador AOT `.metallib` único por domínio com fallback JIT `MTLMathModeSafe` |
| `scar_metal_lib_has_required_fns` | `native/src/metal/scar_metal_loader.h` | ObjC++ | Validador de funções obrigatórias em `MTLLibrary` (AOT e JIT) |
| `scar_metal_expand_jit_includes` | `native/src/metal/scar_metal_loader.h` | ObjC++ | Expansor `once-per-TU` comment-aware de `#include "*.inc"` para MSL JIT |
| `scar_metal_probe_device_available` | `native/src/metal/scar_metal_loader.h` | `Metal` | Sonda única `MTLCreateSystemDefaultDevice` + `newCommandQueue` compartilhada pelos 3 dylibs Metal |
| `scar_metal_is_available` | `native/include/scar_api.h` | `C/ObjC++` | API pública de disponibilidade Metal do codec (`libscar_codec_metal`) |
| `scar_titan_metal_is_available` | `native/include/scar_api.h` | `C/ObjC++` | API pública de disponibilidade Metal do motor Titan (`libscar_titan_metal`) |
| `scar_qw4_metal_is_available` | `native/include/scar_qw4_engine.h` | `C/ObjC++` | API pública de disponibilidade Metal do motor PoC Qw4 (`libscar_qw4_metal`) |
| `scar_metal_make_pso_common` | `native/src/metal/scar_metal_loader.h` | ObjC++ | Construtor único de `MTLComputePipelineState` compartilhado por `scar_metal_infer.mm`, `scar_scientific_metal.mm` e `scar_qw4_metal.mm` |
| `msl_frexp_ieee_bits` | `native/src/metal/scar_metal_common.metal.inc` | MSL | Extração bit-exata de expoente `2^E` em MSL |
| `msl_fwht64_simd32_norm` | `native/src/metal/scar_metal_common.metal.inc` | MSL | `FWHT-64` 32-lane SIMD normalizada prescale-safe |
| `msl_tg_reduce_sum` | `native/src/metal/scar_metal_common.metal.inc` | MSL | Redução threadgroup soma FP32 |
| `msl_num_simdgroups` | `native/src/metal/scar_metal_common.metal.inc` | MSL | Contador único `max(tg_size >> 5u, 1u)` de SIMD groups ativos por threadgroup |
| `SCAR_MSL_E8_LUT_H4_STRIDE` | `native/src/metal/scar_titan_shaders.metal` | MSL | Stride coprimo `3u` de `s_lut_h4[256*3]` 0-ULP `half4` em `k_e8_fwht64_ternary_gemm` |
| `SCAR_MSL_MOS_CHUNK_SIMDS` | `native/src/metal/scar_titan_shaders.metal` | MSL | Largura `8u` (`SCAR_GPU_1D_BLOCK_256 >> 5u`) do buffer `s_mos_chunk_g` de roteamento paralelo `MoS` |
| `SCAR_MSL_CAYLEY_UV_TILE_C` | `native/src/metal/scar_titan_shaders.metal` | MSL | Largura `64u` do tile SRAM `U/V` (`2*24*64=3072 <= 4096`) em `s_cond_ab[4096]` no `k_cayley_mos_schur_strang_indirect` |
| `msl_tg_reduce_max` | `native/src/metal/scar_metal_common.metal.inc` | MSL | Redução threadgroup máximo FP32 |
| `msl_tg_reduce_min_uint` | `native/src/metal/scar_metal_common.metal.inc` | MSL | Redução threadgroup mínimo `uint` para desempate/limites determinísticos |
| `msl_tg_reduce_max_uint` | `native/src/metal/scar_metal_common.metal.inc` | MSL | Redução threadgroup máximo `uint` 100% FTZ-imune para bit-max IEEE-754 |
| `msl_tg_reduce_sum_dd` | `native/src/metal/scar_metal_common.metal.inc` | MSL | Redução threadgroup soma *double-float* 48-bit |
| `msl_unit_row_2e_generic` | `native/src/metal/scar_titan_shaders.metal` | MSL | Template único de normalização `2^E` (`_tg` e `_dev`) |
| `msl_safe_state_cos_serial` | `native/src/metal/scar_titan_shaders.metal` | MSL | Cosseno serial `2^E`-seguro em MSL |
| `msl_safe_state_dot_serial` | `native/src/metal/scar_titan_shaders.metal` | MSL | Produto interno serial `2^E`-seguro em MSL |
| `msl_safe_state_cos_dev` | `native/src/metal/scar_metal_common.metal.inc` | MSL | Cosseno seguro `2^E` cooperativo em memória device |
| `msl_zero_preserving_sat_generic` | `native/src/metal/scar_titan_shaders.metal` | MSL | Template único de saturação zero-preserving (`_tg` e `_dev`) |
| `msl_sanitize_state_unit_vec_dev` | `native/src/metal/scar_titan_shaders.metal` | MSL | Sanitização condicional de estado unitário em device |
| `msl_tsallis15_bisect_tau_generic` | `native/src/metal/scar_metal_common.metal.inc` | MSL | Template único de bisseção $\tau^*$ `Tsallis-1.5` (`_tg` e `_dev`) |
| `msl_tsallis15_probs_generic` | `native/src/metal/scar_metal_common.metal.inc` | MSL | Template único `Tsallis-1.5` (`_tg` e `_dev`) |
| `msl_apply_cap_gain_and_zmax_dev` | `native/src/metal/scar_titan_shaders.metal` | MSL | Ganho adaptativo `cap_gain` (`m_8`) + `zmax` em device |
| `msl_goldenslice_project_generic` | `native/src/metal/scar_titan_shaders.metal` | MSL | Template único de projeção `GoldenSlice` `I - U_lang^T U_lang` |
| `msl_frontend_wave_rep_morpheme_generic` | `native/src/metal/scar_titan_shaders.metal` | MSL | Template único `ByteShockFrontEnd` 7-tap + `rep1..3` + morfema |
| `msl_reflex_score_and_surprise_generic` | `native/src/metal/scar_titan_shaders.metal` | MSL | Template único de surpresa reflexa `Tsallis-1.5` (`V<=2048` SRAM e `V>2048` device, `2×`) |
| `msl_behrens_scharf_clean_qk_generic` | `native/src/metal/scar_titan_shaders.metal` | MSL | Template único de limpeza oblíqua `Behrens–Scharf` em `Q/K` |
| `msl_proper_time_so2_rotate_block64_dev` | `native/src/metal/scar_titan_shaders.metal` | MSL | Rotação planar `SO(2)` Block-64 de tempo próprio em device |
| `msl_tricompass_build_dev` | `native/src/metal/scar_titan_shaders.metal` | MSL | Construtor único de entrada `Tri-Compass` + update `h_prev` |
| `msl_pack_flow_cond_dev` | `native/src/metal/scar_titan_shaders.metal` | MSL | Empacotador único `[h_cond \| bus_p \| tau4? \| 0]` |
| `msl_biorth_chol_trsm_generic` | `native/src/metal/scar_titan_shaders.metal` | MSL | Template único TRSM Cholesky biortogonal (`_tg` e `_dev`, `2×`) |
| `msl_uscar_v2_query_row_o1` | `native/src/metal/scar_metal_common.metal.inc` | MSL | Template único de consulta `.uscar v2` (`SCache` e `Ghost-Jump`, `2×`) |
| `msl_scache_ring_biorth_readout_generic` | `native/src/metal/scar_titan_shaders.metal` | MSL | Template único de leitura `SlidingRing + BiorthogonalDualWheel` (`SCache` e `Ghost-Jump`, `2×`) |
| `msl_schur_solve_tile` | `native/src/metal/scar_titan_shaders.metal` | MSL | Template `<KTile>` solver Schur `2x2` simétrico compactado + fallback `2r x 2r` para `Cayley–Woodbury` |
| `msl_eval_uv_factor` | `native/src/metal/scar_titan_shaders.metal` | MSL | Avaliador on-the-fly de fatores `(U, V)` base + `MoS` 2-bit |
| `msl_compute_uv_2e_scales_tg` | `native/src/metal/scar_titan_shaders.metal` | MSL | Normalizador `2^E` de colunas geradoras `(U, V)` em MSL |
| `msl_sci2d_decode_one_block64` | `native/src/metal/scar_codec_shaders.metal` | MSL | Decodificador único de bloco-64 `SC2DSCAR v2` compartilhado por `gather` e `decode` |
| `msl_sci2d_quant_write_zero_blk` | `native/src/metal/scar_codec_shaders.metal` | MSL | Emissor unificado de bloco-zero / Gate G0 em `msl_sci2d_quantize_blocks_impl` |
| `MslQuantLutSmem` | `native/src/metal/scar_codec_shaders.metal` | MSL | Arena SRAM templated `<UseE8>` (`e8_h[256][8]` `4 KiB` vs `d4[256][4]+hn2` `5 KiB`) carregada 1×/TG |
| `MslQuantSmem` | `native/src/metal/scar_codec_shaders.metal` | MSL | Arena TG persistente templated `<UseE8>` de `msl_sci2d_quantize_blocks_impl` |
| `msl_sci2d_quantize_blocks_impl` | `native/src/metal/scar_codec_shaders.metal` | MSL | Template único grid-stride persistente Block-64 `<UseE8>` para kernels D4 e E8 |
| `SCAR_MSL_RUIZ_KEY_EXP_BIAS` | `native/src/metal/scar_codec_shaders.metal` | MSL | Bias `1024` da chave monotônica 32-bit Ruiz 600-décadas |
| `SCAR_MSL_RUIZ_KEY_MANT_BITS` | `native/src/metal/scar_codec_shaders.metal` | MSL | Largura `21u` de mantissa da chave monotônica 32-bit Ruiz |
| `SCAR_MSL_RUIZ_KEY_F32_SHIFT` | `native/src/metal/scar_codec_shaders.metal` | MSL | Shift `2u` FP32->21b da chave monotônica 32-bit Ruiz |
| `msl_ruiz_equilibrate_from_exp_mant` | `native/src/metal/scar_codec_shaders.metal` | MSL | Equilibrador único Ruiz `2^E + FP16` + deadband `[0.25, 4.0]` em MSL |
| `msl_oblique_is_fast_range` | `native/src/metal/scar_codec_shaders.metal` | MSL | Guarda única de faixa rápida 48-bit DD vs exata `MslDdExp` no projetor oblíquo |
| `msl_oblique_scan_basis_local` | `native/src/metal/scar_codec_shaders.metal` | MSL | Varredura cooperativa de faixa dinâmica `(u_tilde_j, u_j)` do projetor oblíquo |
| `msl_oblique_pass2_elem_fast` | `native/src/metal/scar_codec_shaders.metal` | MSL | Epílogo Pass-2 48-bit DD templated `<CoeffStride>` do projetor oblíquo |
| `msl_oblique_pass2_elem_dd_exp` | `native/src/metal/scar_codec_shaders.metal` | MSL | Epílogo Pass-2 `MslDdExp` templated `<CoeffStride>` do projetor oblíquo |
| `MslObliqueTiledSmem` | `native/src/metal/scar_codec_shaders.metal` | MSL | Arena TG SRAM templated `<MaxR>` (`r16` `7.69 KiB` / `r64` `22.69 KiB`) do projetor oblíquo |
| `msl_oblique_proj_apply_tiled32_impl` | `native/src/metal/scar_codec_shaders.metal` | MSL | Template único 32-frame coalescido do projetor oblíquo em MSL (`r16` e `r64`, `2×`) |
| `scar_metal_commit_and_wait_common` | `native/src/metal/scar_metal_loader.h` | ObjC++ | Commit/wait/status `MTLCommandBufferStatusCompleted` único |
| `msl_fwht64_load_norm_simd32` | `native/src/metal/scar_metal_common.metal.inc` | MSL | Carga + Rademacher + `FWHT-64` normalizado SIMD32 em tile SRAM |
| `msl_e8_octad_dot8_generic` | `native/src/metal/scar_metal_common.metal.inc` | MSL | Produto interno de octade `Gosset E8` templated `<SanitizeSrc, SrcPtr>` |
| `msl_simplex_head_mix_logits_generic` | `native/src/metal/scar_titan_shaders.metal` | MSL | Misturador SIMD-group 3-âncoras `<ComputeWorldSup, HfPtr>` (`k_head_tsallis15_readout` + `k_gj_readout_step`) |
| `msl_fwht64_tg` | `native/src/metal/scar_codec_shaders.metal` | MSL | Transformada `FWHT-64` cooperativa em threadgroup |
| `msl_unscale_bilateral_2e_f32` | `native/src/metal/scar_metal_common.metal.inc` | MSL | Unscale bilateral 0-ULP FP64-equivalente `uint64` puro |
| `msl_tg_cdf_tile_step` | `native/src/metal/scar_metal_common.metal.inc` | MSL | Passo cooperativo de varredura CDF por tile `Tsallis-1.5 + Noble-8 QMC` |
| `SCAR_METAL_GEMM_DIRECT_N_MAX` | `native/src/metal/scar_metal_loader.h` | ObjC++ | Limiar `64u` de linhas para despacho 2D + pré-estágio 1-TG Zero-Sync em `scar_metal_infer.mm` |
| `SCAR_METAL_ZC_HARD_WIN_CAP_BYTES` | `native/src/metal/scar_metal_loader.h` | ObjC++ | Teto rígido `2 GiB` por janela `MTLBuffer bytesNoCopy` multi-janela `mmap` |
| `SCAR_METAL_ZC_MAX_WINDOWS` | `native/src/metal/scar_metal_loader.h` | ObjC++ | Teto anti-DoS `4096u` de janelas `MTLBuffer` por arquivo mapeado |
| `SCAR_METAL_MOE_MAX_POOLS` | `native/include/scar_qw4_internal.h` | ObjC++ | Teto canônico `4u` de buffers de pool GPU Multi-Pool S3-FIFO MoE (`<= 4 × 2 GiB`) |
| `scar_metal_clamped_tg` | `native/src/metal/scar_metal_loader.h` | ObjC++ | Clamp portátil de `want` threads/TG ao múltiplo de `threadExecutionWidth <= maxTotalThreadsPerThreadgroup` |
| `scar_metal_clamped_tg_256` | `native/src/metal/scar_metal_loader.h` | ObjC++ | Clamp portátil de `SCAR_GPU_1D_BLOCK_256` delegando a `scar_metal_clamped_tg` |
| `scar_metal_encode_stage_common` | `native/src/metal/scar_metal_loader.h` | ObjC++ | Codificador único 1D/2D de estágio de pipeline com offsets explícitos |
| `scar_metal_encode_oblique_proj_into` | `native/src/metal/scar_metal_loader.h` | ObjC++ | Encoder Zero-Sync do projetor oblíquo `Behrens–Scharf`/`GoldenSlice` em `MTLComputeCommandEncoder` existente |
| `ScarMetalZcSpan` | `native/src/metal/scar_metal_loader.h` | ObjC++ | Descritor de intervalo `(off, len)` para fatiamento multi-janela sem partir tensores |
| `ScarMetalZcWindow` | `native/src/metal/scar_metal_loader.h` | ObjC++ | Janela `16 KiB`-alinhada `[start_off, end_off)` + `__strong id<MTLBuffer>` Zero-Copy (`7×`) |
| `ScarMetalZeroCopyFile` | `native/src/metal/scar_metal_loader.h` | ObjC++ | Contêiner RAII ARC-safe de `mmap` multi-janela `<= min(maxBufferLength/2, 2 GiB)` |
| `scar_metal_zc_default_window_cap` | `native/src/metal/scar_metal_loader.h` | ObjC++ | Fonte única do teto padrão de janela `min(maxBufferLength/2, 2 GiB)` alinhado a `page_sz` |
| `scar_metal_parse_env_u64_strict` | `native/src/metal/scar_metal_loader.h` | ObjC++ | Parser estrito fail-closed (somente dígitos, `1`/`0`/`-1`) de variáveis de ambiente `uint64_t` (`SCAR_METAL_ZC_WINDOW_BYTES` + `SCAR_METAL_MOE_LRU_*`) |
| `scar_metal_zc_parse_env_window_bytes` | `native/src/metal/scar_metal_loader.h` | ObjC++ | Parser estrito (somente dígitos, fail-closed) do override `SCAR_METAL_ZC_WINDOW_BYTES` |
| `scar_metal_zc_mmap_open` | `native/src/metal/scar_metal_loader.h` | ObjC++ | Abertura `mmap` preservando `MAP_SHARED` (`.uscar v2` GDPR/RRR) e `scar_mmap_open` |
| `scar_metal_zc_attach_single_window` | `native/src/metal/scar_metal_loader.h` | ObjC++ | Anexo monolítico Zero-Copy `<= maxBufferLength` para `.uscar v2` e arquivos pequenos |
| `scar_metal_zc_attach_windows_ex` | `native/src/metal/scar_metal_loader.h` | ObjC++ | Empacotador multi-janela Zero-Copy `16 KiB`-alinhado com `max_gap_bytes` (esparso seletivo sem cruzar lacunas de slabs MoE ou legado `SIZE_MAX`) |
| `scar_metal_zc_attach_windows` | `native/src/metal/scar_metal_loader.h` | ObjC++ | Empacotador guloso `16 KiB`-alinhado de janelas `MTLBuffer` sem partir descritores (`4×`, delega a `scar_metal_zc_attach_windows_ex(..., SIZE_MAX)`) |
| `scar_metal_zc_resolve` | `native/src/metal/scar_metal_loader.h` | ObjC++ | Resolvedor $\mathcal{O}(\log W)$ `lower_bound` overflow-safe `(byte_off, byte_len) -> (MTLBuffer, rel_off)` |
| `msl_e8_gemm_n_active` | `native/src/metal/scar_titan_shaders.metal` | MSL | Contador único de linhas ativas por `tier_slot` compartilhado pelos 3 kernels GEMM `E8+Ternário` |
| `msl_e8_gemm_load_e8_lut_tg` | `native/src/metal/scar_titan_shaders.metal` | MSL | Carga cooperativa da LUT canônica `E8` em `half4` SRAM (`stride=3`, `3×` em MSL: fundido + pré-estagiado) |
| `msl_e8_gemm_row_2e_prep` | `native/src/metal/scar_titan_shaders.metal` | MSL | Preparador FTZ-imune `2^E` de linha sanitizando `NaN`/`±Inf` antes do `uint` bit-max |
| `msl_e8_gemm_fwht64_tile_tg` | `native/src/metal/scar_titan_shaders.metal` | MSL | Template único `<EmitHalf>` `FWHT-64` por tile + normalização `2^E` por bloco-64 em `half2` |
| `msl_e8_gemm_a_tern_accum_tg` | `native/src/metal/scar_titan_shaders.metal` | MSL | Template único `<ZPtr>` acumulador `A_tern @ s_xrot` (SRAM `s_ztern` + device `pre_ztern`, `3×` em MSL) |
| `msl_e8_gemm_b_tern_accum_tile` | `native/src/metal/scar_titan_shaders.metal` | MSL | Epílogo único `B_tern @ s_ztern` compartilhado por GEMM fundido e consumidor pré-estagiado |
| `msl_unit64_simd_pair` | `native/src/metal/scar_titan_shaders.metal` | MSL | Normalização `unit_2e` 64-dim em 1 SIMD group (`0 B` SRAM, extreme-safe, `5×` em `SCache MH` / `inner WY` / `Ghost-Jump`) |
| `msl_tg_tsallis15_select_qmc_generic` | `native/src/metal/scar_metal_common.metal.inc` | MSL | Template único `<ProbsPtr>` seletor cooperativo `Tsallis-1.5 + Noble-8 QMC` (`device` full-vocab + `threadgroup` SRAM em `k_qw4_tsallis15_stage3`) |
| `msl_tg_tsallis15_select_qmc_u32` | `native/src/metal/scar_metal_common.metal.inc` | MSL | Wrapper `device const float*` sobre `msl_tg_tsallis15_select_qmc_generic` (`k_head_tsallis15_readout` + fallback `k_qw4_tsallis15_stage3`) |
| `msl_atomic_sat_add_q15_u32` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Acumulador CAS lock-free saturado Q15 `<= 1u << 30` (`ring_attn_q15` + `biorth_attn_q15` em `k_qw4_scache_mh_recall`) |
| `msl_top8_insert_f32` | `native/src/metal/scar_metal_common.metal.inc` | MSL | Inserção ordenada Top-8 em registradores por thread (`msl_apply_cap_gain_and_zmax_dev`, `msl_top8_margin_tg_top8`, `k_qw4_tsallis15_stage1`) |
| `msl_top8_extract_margin_f32` | `native/src/metal/scar_metal_common.metal.inc` | MSL | Extrator cooperativo overflow-safe de margem `m_8` sobre Top-8 local (`msl_apply_cap_gain_and_zmax_dev`, `msl_top8_margin_tg_top8`) |
| `msl_tsallis15_probs_from_tau_generic` | `native/src/metal/scar_metal_common.metal.inc` | MSL | Template único de emissão de probabilidades `Tsallis-1.5` a partir de $\tau^*$ pré-bisseccionado |
| `msl_qw4_rms_norm_2e_generic` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Template único `<IsDevice, InPtr, OutPtr>` RMS norm `2^E` bit-level FTZ-imune sem `eps` |
| `msl_qw4_bits_is_pos_finite` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Predicado bit-level `uint` positivo finito imune a AGX FTZ em subnormais `1e-42f` |
| `msl_qw4_bits_is_nonzero_finite` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Predicado bit-level `uint` não-zero finito imune a AGX FTZ em subnormais `1e-42f` |
| `msl_qw4_block_scale_bits` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Leitor bit-level `uint` de escala de bloco FP16/FP32 preservando subnormais `1e-42f` |
| `msl_qw4_fma_2e_bits` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Acumulador FMA `2^E` bit-level FTZ-imune `(au, bu) -> (acc_m, acc_e)` contra `(+Inf)+(-Inf)=NaN` e subnormais `1e-42f` |
| `msl_qw4_unit_row_2e_knorm_generic` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Template único `<IsDevice, SatL2 = false, VecPtr>` normalização `2^E` retornando `knorm_u32` empacotado 32-bit (`msl_qw4_unit_row_2e_generic` + `k_qw4_scache_mh_biorth_update`) |
| `msl_qw4_unit_row_2e_generic` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Template único `<IsDevice, SatL2 = false, VecPtr>` normalização unitária `2^E` delegando a `msl_qw4_unit_row_2e_knorm_generic` |
| `msl_qw4_resolve_gemv_slot` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Resolvedor indireto de slot + multi-pool (`blob_base0..3` por `sl.pool_idx & 3u`) compartilhado pelos kernels GEMV/GEMM Qw4 (`prep_tiles`/`prep_tiles_blk64`/`prep_scar`/`block_gemv`/`block_gemm`) |
| `msl_qw4_f16x4_to_f32x4_finite` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Conversão vetorial `ushort4` FP16 -> `float4` finito com máscara NaN/Inf (`k_qw4_raw_f16_gemv` + `k_qw4_raw_f16_gemm`) |
| `msl_qw4_raw_f16_epilogue` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Epílogo de soma `2^E` (`alpha`) + portas racionais $C^1$ (`raw`/`c1_logistic`/`c1_x_logistic`/`2*c1_logistic`) |
| `msl_qw4_deltanet_gate_params` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Cálculo exato `2^E` dos gates `(g_decay, beta)` de `Gated DeltaNet` |
| `msl_qw4_so2_rotate_head_generic` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Template único de rotação planar `SO(2)` de cabeça (`device`/`threadgroup`) |
| `msl_qw4_prep_tile_elem_2e` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Pré-escalonamento `2^E` de coluna |
| `msl_qw4_scan_tile_e_span` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Varredura SIMD32 única de amplitude `tile_e <= 64` + `SCAR_SCI2D_SUBFLAG_FP16_SCALES` |
| `msl_qw4_block_accum_2e` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Acumulador exato lento `2^E` por bloco |
| `msl_qw4_f16_to_f32_finite` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Conversão escalar hardware `ushort` FP16 -> `float` finito (zera NaN/Inf, fallback subnormal AGX-FTZ-seguro, `12×` nos kernels `k_qw4_*`) |
| `msl_qw4_fwht_inv_sqrt` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Fator de normalização FWHT-64/512/1024 |
| `msl_qw4_block_accum_hybrid` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Acumulador híbrido normal-range fast-path / fallback Law-7 `2^E` com `t_scale` pré-calculado |
| `msl_qw4_merge_fast_acc_2e` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Redução única `simd_sum(fast_acc)` + fusão em `(lane_m, lane_e)` apenas na `lane == 0u` compartilhada por `k_qw4_block_gemv` (`sub = 0..rps-1`) e `k_qw4_block_gemm` |
| `msl_qw4_block_finalize_row_2e` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Finalizador único de linha/token `fast_only` / `2^E` + `msl_unscale_bilateral_2e_f32` |
| `msl_qw4_f32x4_is_fast_normal` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Predicado vetorial único de faixa normal `|x| ∈ {0} ∪ [2^-40, 2^40]` |
| `msl_qw4_raw_f16_vec4_chunk_step` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Passo híbrido 128-col normal-range / Law-7 `2^E` (usando `simd_min`, zero `simd_all`) |
| `msl_qw4_raw_f16_vec4_finalize` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Finalizador único de fusão `fast_acc + (row_m, row_e)` |
| `msl_qw4_map_ring_slot` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Mapeador único índice lógico -> slot global `ScarRingBank` nos 3 pontos de `k_qw4_scache_mh_recall` |
| `msl_qw4_map_biorth_slot_pref` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Mapeador $\mathcal{O}(1)$ (`all_full`) / busca binária `s_bpref[kb+1]` multi-bucket Biorth (`6p` + `6c`) |
| `msl_qw4_ring_load_f32` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Leitor unificado FP32/FP16 `2^E` de `ring_k`/`ring_v` |
| `msl_qw4_ring_slot_score_sg` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Score SIMDgroup `2^E` FP32/FP16 de slot do `ScarRingBank` |
| `msl_qw4_resolve_gemm_chunk` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Resolvedor único de chunk/slot `ep.mode 0/1/2` (`k_qw4_block_gemm` + `k_qw4_block_gemm_i4_sgm`) |
| `msl_qw4_col_spike_term_2e` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Acumulador `2^E` `COL_SPIKE_FP16` (`k_qw4_block_gemm` + `k_qw4_block_gemm_i4_sgm` hot/cold) |
| `msl_qw4_raw_f16_row_exact_2e` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Dot SIMD32 `2^E` exato FP16 bruto (`k_qw4_raw_f16_gemm` + `k_qw4_raw_f16_gemm_sgm` cold) |
| `msl_qw4_sgm_mma_step` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Template único `<MR, MT, MR_CAP, MT_CAP>` micro-step `simdgroup_matrix` com streaming de `ma` (`MT+1` regs; `<2,2>` em `raw_f16_gemm_sgm` + `6p`, `<2,4,4,4>`/`<4,4,4,4>` em `i4_sgm`) |
| `msl_qw4_sgm_subhalf_err` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Erro exato sub-half pré-scale FTZ-imune hoisted acima de `SCAR_MSL_ENABLE_SGM` (`msl_qw4_sgm_subhalf_err4` + `raw_f16_gemm_sgm` + `SCACHE_PREP_Q_SO2` + `6p`) |
| `msl_qw4_sgm_subhalf_err4` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Acumulador vetorial 4-lanes de erro sub-half hoisted acima de `SCAR_MSL_ENABLE_SGM` (`k_qw4_block_gemm_i4_sgm` + `k_qw4_raw_f16_gemm_sgm` `use_vec4`) |
| `msl_qw4_sgm_store` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Template único `<MR, MT, MR_CAP, MT_CAP>` store SRAM `simdgroup_float8x8` (`<2,2>` em `raw_f16_gemm_sgm` + `6p`, `<2,4,4,4>`/`<4,4,4,4>` em `i4_sgm`) |
| `msl_qw4_engram_fuse_stream` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Helper único por stream PLE/Engram (RMS + dot `2^E` + porta $C^1$ + `norm_conv`) |
| `msl_qw4_scache_add_q15_slot` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Helper único de reforço Q15 não-local com rampa `[4..16]` (`Ring` + `Biorth` + intra-chunk `d_intra_q15`) |
| `msl_qw4_scache_accum_cand_tile` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Helper único de acumulação V em tiles de 64 com máscara Law-7 `2^E` compartilhado em `k_qw4_scache_mh_recall` |
| `msl_qw4_scache_accum_slow_v_2e` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Helper único de fallback frio Law-7 `2^E` sobre `d_work` para canais marcados em `s_v_slow_mask` (`r_sc[17]` + denso em `k_qw4_scache_mh_recall`) |
| `msl_qw4_scale_dot_2e_f32` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Escalador `2^E` `0.0-ULP` de produto interno |
| `msl_qw4_scale_dot_2e_knorm_f32` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Escalador `2^E` Biorth fundindo `sc_biorth_knorm` 32-bit em `k_qw4_scache_score_precomp` e `k_qw4_scache_mh_recall` |
| `msl_qw4_simd32_dot_2e_exact_generic` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Template `<PtrA>` dot SIMD32 `2^E` exato FP32 |
| `msl_qw4_simd32_dot_2e_exact_f16_generic` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Template `<PtrA>` dot SIMD32 `2^E` exato FP16 |
| `msl_load_aligned_f32x4` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Overload 128-bit alinhado `float4` para `threadgroup`/`device` (`msl_qw4_simd32_dot_2e_tg_dev` + `msl_qw4_simd32_dot_2e_tg_dev_f16`) |
| `msl_qw4_simd32_dot_2e_tg_dev` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Template `<PtrA>` produto interno SIMD32 híbrido normal-range `float4` Lei 7/8 / exato `2^E` (`msl_qw4_ring_slot_score_sg` + `k_qw4_scache_score_precomp` + `k_qw4_scache_mh_recall`) |
| `msl_qw4_simd32_dot_2e_tg_dev_f16` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Template `<PtrA>` produto interno SIMD32 híbrido `float4`×`ushort4` + `2^E` FTZ-imune (`msl_qw4_ring_slot_score_sg` + `k_qw4_scache_score_precomp` + `k_qw4_scache_mh_recall`) |
| `msl_qw4_dn_recur_batch_reg` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Template `<SubShift>` (`4u`/`5u`) de recorrência DeltaNet residente em registradores `0` barreiras no loop `b` (`k_qw4_deltanet_recur_batch`) |
| `msl_qw4_wfast_dot_2e` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Template `<BPtr>` híbrido `float4` Lei 7/8 / exato `2^E` de produto interno `W_fast` (`k_qw4_scache_mh_update` + `k_qw4_scache_mh_recall`) |
| `msl_qw4_scache_load_v_elem` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Loader unificado Ring/Sink/Biorth de elemento `V` com `v_exp` |
| `msl_qw4_scache_read_score` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Template `<ChunkEn>` leitor unificado de score (`6c` e 100% read-only `6c_chunk`) |
| `msl_qw4_f16_bits_to_half_finite` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Sanitizador único `ushort -> half` finito (`NaN/Inf/-0.0h -> +0.0h`) compartilhado por `k_qw4_raw_f16_gemm_sgm` e `k_qw4_scache_score_precomp` |
| `msl_qw4_f32_scale_pow2_f32` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Escalador `0.0-ULP` inteiro puro AGX-FTZ-imune por expoente `2^e` (`e ∈ [-254, +254]`, zero multiply FP32, hoisted acima de `SCAR_MSL_ENABLE_SGM`) em `SCACHE_PREP_Q_SO2` e `6p` |
| `msl_qw4_fp16_fast_scale_f32` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Escalador rápido `0.0-ULP` FTZ-imune de expoente `2^E` em `[-30, 30]` para FP16 finito (`msl_qw4_biorth_parallel_chol_trsm` + `k_qw4_scache_mh_biorth_update` + `msl_qw4_scache_accum_cand_tile` `8×`) |
| `msl_qw4_biorth_load_f32` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Leitor unificado FP32/`2^E`-FP16 de `biorth_k`/`biorth_v` com expoente hoisted (`msl_qw4_biorth_parallel_chol_trsm` + `k_qw4_scache_mh_biorth_update` `9×`) |
| `msl_qw4_biorth_parallel_chol_trsm` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Cholesky right-looking paralelo `b_stride=bmax` + fast-path DD Lei 7 + TRSM in-place em `ginv_h` + `BIORTH_FP16` (`bk_u16`/`bke_h` via `msl_qw4_biorth_load_f32`, `2×` em `k_qw4_scache_mh_biorth_update`) |
| `msl_qw4_scache_load_meta_prefix` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Loader unificado de metadados de bancos + prefix-sum Biorth in-place em `s_bpref` (`-512 B` SRAM, `6p` + `6c` + `6c_chunk`) |
| `msl_qw4_scache_load_active_set` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Template `<ChunkEn>` carregador 1-passo (`n_tot<=4352`) / filtro exato 2-passos (`4352<n_tot<=10312`) em `r_sc[17]` (`6c` + `6c_chunk`) |
| `msl_qw4_scache_reg_tsallis15_accum` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Bisseção `Tsallis-1.5` residente em registradores + Q15 + compactação SIMD + acumulação V em tiles (`6c` + `6c_chunk`) |
| `msl_qw4_scache_apply_wfast_gist` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Epílogo único de gist associativo `W_fast` com `msl_qw4_simd32_unit_row_2e` + matvec coalescido half-warp 16-lane (`6c` + `6c_chunk`) |
| `msl_qw4_simd32_unit_row_2e` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Template `<VecPtr>` normalização unitária `2^E` SIMD32 sem barreiras internas (AGX-FTZ & DD exato, `6a` + `msl_qw4_scache_apply_wfast_gist`) |
| `msl_qw4_simd32_biorth_route_bucket_tg` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Roteamento Walsh–Rademacher `H_8` SIMD32 sem barreiras internas compartilhado por `6a` e `6b` (paridade exata chunked/single-token) |
| `Qw4LatLutSmem` | `native/src/metal/scar_qw4_shaders.metal` | MSL | União `2 KiB` `0.0-ULP` em SRAM (`char4 e8_2x[512]` / `char4 d4_q[256]` / `ushort e8h_u16[1024]` / `uint4 e8h_u4[128]`) |
| `msl_qw4_round_clamp_lat_i4` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Arredondador inteiro UB-safe `[-8..+8]` para carga da LUT `E8`/`D4` em SRAM (`msl_qw4_init_lat_lut_smem`) |
| `msl_qw4_init_lat_lut_smem` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Inicializador cooperativo de `Qw4LatLutSmem` (`0` leituras/`0` barreiras em `INT4_BLK64`; `block_gemv` + `block_gemm` + `i4_sgm`) |
| `msl_qw4_d4_unpack_quad_f32x4` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Desempacotador `0.0-ULP` de quadra `D4 VQ4` via `Qw4LatLutSmem` (`d4_quad_dot` + `block_gemm` + `i4_sgm`) |
| `msl_qw4_e8_octad_dot_f32` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Produto interno FMA-fundido `0.0-ULP` de octeto `Gosset E8`/`E8-MS`/`Twisted-E8` via `Qw4LatLutSmem` (`msl_qw4_block_sub4_dot` + `msl_qw4_block_sub4_dot_twisted_gemv`) |
| `msl_qw4_block_sub4_dot` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Dot unificado 16-colunas `INT4_BLK64`/`GOSSET_E8`/`E8H_12B`/`E8H_14B_PURE`/`D4_VQ4` compartilhado por `k_qw4_block_gemv` e `msl_qw4_block_sub4_dot_direct` |
| `msl_qw4_scar_tb_val_f32` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Extrator único de peso `TB[r,k]` (`2-bit` ou `INT4_SCAR`) |
| `msl_qw4_scar_add_term_2e` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Acumulador `2^E` de termo de cicatriz (`2-bit`/`INT4_SCAR`) |
| `msl_qw4_col_spike_accum_xm_2e` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Acumulador `2^E` `COL_SPIKE_FP16` sobre `(xm, xe)` pré-carregado (`msl_qw4_col_spike_term_2e` + `sub = 0..rps-1` em `k_qw4_block_gemv`) |
| `msl_qw4_col_spikes_accum_row_2e` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Loop `2^E` unificado `COL_SPIKE_FP16` |
| `msl_qw4_seal_hier_block` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Selador cooperativo exato `2^E` de bounding-ball `MasterCtrlRing` (Lei 3/7, compartilhado por `3b` single-token e `3b` chunk-end em `k_qw4_scache_mh_update`) |
| `msl_qw4_e8_unpack_octad_f32` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Desempacotador sobrecarregado de octeto `Gosset E8` para `float[8]` (`Qw4LatLutSmem*` SRAM e `device const float4*` vetorizado) |
| `msl_qw4_twisted_decode_octad_f32` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Template único decodificador de octeto `Twisted-E8` (`Dual`/`Race4`/`Triple`/`JointRace4`) compartilhado por `embed_lookup`, `block_gemm`, `block_sub4_dot_direct` e `i4_sgm` |
| `msl_qw4_e8h_sram_octad_f32` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Decodificador branchless algébrico SRAM `Construction-A E8H` (`7/8/9`) via `Qw4LatLutSmem.e8h_u16` (`4×` menos BW SRAM, fail-closed `0xFFFFu`) |
| `msl_qw4_e8h_octad_dot_f32` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Produto interno SRAM `0.5f`-escalado `Construction-A E8H` (`7/8/9`, `msl_qw4_block_sub4_dot` e `msl_qw4_block_sub4_dot_twisted_gemv`) |
| `msl_qw4_twisted_load_sub4_codes` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Carregador de códigos `p1`/`p2`/`p3`/`rot16` `Twisted-E8` (`3..6`) com fast-skip compartilhado por `block_gemv`, `block_gemm`, `block_sub4_dot_direct` e `i4_sgm` |
| `msl_qw4_block_sub4_dot_twisted_gemv` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Dot `Twisted-E8` (`3..6`) e `HOLO4_E8H_14B` (`8`) 16-colunas por dualidade ortogonal sobre planos não-escalados `Q_pl^T x` em `k_qw4_block_gemv` |
| `msl_qw4_block_sub4_dot_direct` | `native/src/metal/scar_qw4_shaders.metal` | MSL | Dot unificado direto 16-colunas para todos os codecs `0..9` (zero planos `x_rot` extras), compartilhado por `k_qw4_block_gemm` slow e `k_qw4_block_gemm_i4_sgm` Step C |
| `msl_sanitize_f32` | `native/src/metal/scar_metal_common.metal.inc` | `MSL` | Sanitizador MSL FP32 (`NaN -> 0`, `±Inf -> ±FLT_MAX`) |
| `msl_qw4_ld_u16` | `native/src/metal/scar_qw4_shaders.metal` | `MSL` | Leitor MSL desalinhamento-seguro de `uint16_t` LE (`Lei 8`) |

### Estado 2 — Uso Único (`<= 1` uso direto ou `1` TU local, Alvo de Promoção Definido)
| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `scar_metal_inc_name_is_safe` | `native/src/metal/scar_metal_loader.h` | Validador fail-closed de nome `.inc` (sem `/`, `\`, `..`, `.` inicial ou NUL), `1×` em `scar_metal_expand_jit_includes` |
| `SCAR_MSL_NEED_INFER_COMMON` | `native/src/metal/scar_metal_common.metal.inc` | Guarda de compilação que omite helpers de inferência + `.uscar v2` do domínio `scar_codec` (`#define` em `scar_{titan,qw4}_shaders.metal`) |
| `msl_solve_rxr` | `native/src/metal/scar_titan_shaders.metal` | Template `<KTile>` solver linear `r x r` com guarda NaN em threadgroup, `1×` em `msl_schur_solve_tile` |
| `msl_tg_reduce_sum_uint` | `native/src/metal/scar_qw4_shaders.metal` | Redução cooperativa soma `uint` Law-3 uniforme para busca binária paralela `elastic_evict` em `k_qw4_scache_mh_update` |
| `MslGhostPenalizedView` | `native/src/metal/scar_titan_shaders.metal` | View indexável para bisseção unificada `msl_tsallis15_bisect_tau_generic` em `msl_tg_ghost_select_qmc_penalized_u32` |
| `msl_tg_ghost_select_qmc_penalized_u32` | `native/src/metal/scar_titan_shaders.metal` | `1×` em `k_gj_readout_step` |
| `msl_tsallis15_prob_at_generic` | `native/src/metal/scar_titan_shaders.metal` | `1×` em `msl_reflex_score_and_surprise_generic` |
| `msl_safe_state_dot_dev` | `native/src/metal/scar_metal_common.metal.inc` | Produto interno cooperativo 1-pass `2^E`-seguro em device, `1×` em `msl_uscar_v2_query_row_o1` |
| `msl_sci2d_quant_eval_cand64` | `native/src/metal/scar_codec_shaders.metal` | `1×` em `msl_sci2d_quantize_blocks_impl` |
| `SCAR_MSL_RUIZ_KEY_EXP_MAX` | `native/src/metal/scar_codec_shaders.metal` | `2047`, `1×` em `scar_metal_sci2d_enc_ruiz_pass2_amax_kernel` |
| `SCAR_MSL_RUIZ_KEY_MANT_MASK` | `native/src/metal/scar_codec_shaders.metal` | `0x1FFFFFu`, `1×` em `scar_metal_sci2d_enc_ruiz_pass2_finalize_kernel` |
| `msl_sci2d_frexp_prod_f32` | `native/src/metal/scar_codec_shaders.metal` | Split `frexp` FTZ-imune `(v_lat * bscale) -> (m, e)`, `2×` local em `decode_one_block64` & `enc_rec_bits` |
| `msl_e8_octad4_dot_h4` | `native/src/metal/scar_titan_shaders.metal` | FMA `half4` por octade com promoção imediata `float4`, `1×` em `k_e8_fwht64_ternary_gemm_pre` |
| `msl_qw4_biorth_woodbury_update` | `native/src/metal/scar_qw4_shaders.metal` | Atualização incremental slim Schur–Woodbury $\mathcal{O}(M^2)$ de $G^{-1}$ e `u_loo`, zero polos duais, `1×` em `k_qw4_scache_mh_biorth_update` |
| `msl_qw4_f16x4_is_fast_normal` | `native/src/metal/scar_qw4_shaders.metal` | Predicado `ushort4` FP16 fast-normal, `1×` em `msl_qw4_simd32_dot_2e_tg_dev_f16` |
| `msl_qw4_int4_unpack16_u2` | `native/src/metal/scar_qw4_shaders.metal` | Desempacotador `INT4_BLK64` 16-nibbles via `uint2` + `extract_bits` para reuso multi-token, `1×` em `k_qw4_block_gemm` |
| `msl_qw4_int4_dot16_u2` | `native/src/metal/scar_qw4_shaders.metal` | Produto escalar `INT4_BLK64` 16-elementos *word-streamed* `4-GPR` `0.0-ULP` (associação esq->dir idêntica), `1×` em `msl_qw4_block_sub4_dot` |
| `msl_qw4_d4_quad_dot_f32` | `native/src/metal/scar_qw4_shaders.metal` | Produto interno `0.0-ULP` de quadra `D4 VQ4` via `msl_qw4_d4_unpack_quad_f32x4`, `1×` em `msl_qw4_block_sub4_dot` |
| `msl_top8_margin_tg_top8` | `native/src/metal/scar_qw4_shaders.metal` | Fusão SRAM Top-8 por TG da Stage 1 (`<= 512` valores, `0` varredura DRAM), `1×` em `k_qw4_tsallis15_stage3` |

### Estado 3 — Dívida DRY Aberta
- **0 itens.**
