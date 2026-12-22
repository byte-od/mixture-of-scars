# Categoria E3 — Shaders `Apple Metal MSL`, Loader AOT & Host Zero-Copy (`src/metal/*`)

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `E3`** · **`111` Estado 1 + `68` Estado 2 = `179` símbolos (`0` Estado 3)**

## Categoria E3 — Shaders `Apple Metal MSL`, Loader AOT & Host Zero-Copy (`src/metal/*`)

### Estado 1 — Canônico Compartilhado (Reuso Obrigatório, Zero Bypass)
| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `scar_metal_load_library_common` | `native/src/metal/scar_metal_loader.h` | Apple Metal ObjC++ | Carregador AOT `.metallib` único com fallback JIT `MTLMathModeSafe` |
| `scar_metal_make_pso_common` | `native/src/metal/scar_metal_loader.h` | Apple Metal ObjC++ | Construtor único de `MTLComputePipelineState` compartilhado por `scar_metal_infer.mm` (`23×`) e `scar_scientific_metal.mm` (`1×` loop) |
| `msl_frexp_ieee_bits` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Extração bit-exata de expoente `2^E` em MSL (`25×`) |
| `msl_fwht64_simd32_norm` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | `FWHT-64` 32-lane SIMD normalizada prescale-safe (`4×`) |
| `msl_tg_reduce_sum` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Redução threadgroup soma FP32 (`30×`) |
| `msl_num_simdgroups` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Contador único `max(tg_size >> 5u, 1u)` de SIMD groups ativos por threadgroup (`6×` em MSL) |
| `SCAR_MSL_E8_LUT_H4_STRIDE` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Stride coprimo `3u` de `s_lut_h4[256*3]` 0-ULP `half4` em `k_e8_fwht64_ternary_gemm` (`7×` em MSL) |
| `SCAR_MSL_MOS_CHUNK_SIMDS` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Largura `8u` (`SCAR_GPU_1D_BLOCK_256 >> 5u`) do buffer `s_mos_chunk_g` de roteamento paralelo `MoS` (`2×` em MSL) |
| `SCAR_MSL_CAYLEY_UV_TILE_C` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Largura `64u` do tile SRAM `U/V` (`2*24*64=3072 <= 4096`) em `s_cond_ab[4096]` no `k_cayley_mos_schur_strang_indirect` |
| `msl_tg_reduce_max` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Redução threadgroup máximo FP32 (`24×`) |
| `msl_tg_reduce_min_uint` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Redução threadgroup mínimo `uint` para desempate/limites determinísticos (`6×`) |
| `msl_tg_reduce_max_uint` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Redução threadgroup máximo `uint` 100% FTZ-imune para bit-max IEEE-754 (`6×`) |
| `msl_tg_reduce_sum_dd` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Redução threadgroup soma *double-float* 48-bit (`7×`) |
| `msl_unit_row_2e_generic` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Template único de normalização `2^E` (`_tg` e `_dev`) |
| `msl_safe_state_cos_serial` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Cosseno serial `2^E`-seguro em MSL (`6×`) |
| `msl_safe_state_dot_serial` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Produto interno serial `2^E`-seguro em MSL (`6×`) |
| `msl_safe_state_cos_dev` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Cosseno seguro `2^E` cooperativo em memória device (`2×` em MSL) |
| `msl_zero_preserving_sat_generic` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Template único de saturação zero-preserving (`_tg` e `_dev`) |
| `msl_sanitize_state_unit_vec_dev` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Sanitização condicional de estado unitário em device (`3×`) |
| `msl_tsallis15_bisect_tau_generic` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Template único de bisseção $\tau^*$ `Tsallis-1.5` (`_tg` e `_dev`) |
| `msl_tsallis15_probs_generic` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Template único `Tsallis-1.5` (`_tg` e `_dev`) |
| `msl_apply_cap_gain_and_zmax_dev` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Ganho adaptativo `cap_gain` (`m_8`) + `zmax` em device (`2×`) |
| `msl_goldenslice_project_generic` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Template único de projeção `GoldenSlice` `I - U_lang^T U_lang` (`3×`) |
| `msl_frontend_wave_rep_morpheme_generic` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Template único `ByteShockFrontEnd` 7-tap + `rep1..3` + morfema (`3×`) |
| `msl_reflex_score_and_surprise_generic` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Template único de surpresa reflexa `Tsallis-1.5` (`V<=2048` SRAM e `V>2048` device, `2×`) |
| `msl_behrens_scharf_clean_qk_generic` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Template único de limpeza oblíqua `Behrens–Scharf` em `Q/K` (`2×`) |
| `msl_proper_time_so2_rotate_block64_dev` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Rotação planar `SO(2)` Block-64 de tempo próprio em device (`2×`) |
| `msl_tricompass_build_dev` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Construtor único de entrada `Tri-Compass` + update `h_prev` (`2×`) |
| `msl_pack_flow_cond_dev` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Empacotador único `[h_cond \| bus_p \| tau4? \| 0]` (`3×`) |
| `msl_biorth_chol_trsm_generic` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Template único TRSM Cholesky biortogonal (`_tg` e `_dev`, `2×`) |
| `msl_uscar_v2_query_row_o1` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Template único de consulta `.uscar v2` (`SCache` e `Ghost-Jump`, `2×`) |
| `msl_scache_ring_biorth_readout_generic` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Template único de leitura `SlidingRing + BiorthogonalDualWheel` (`SCache` e `Ghost-Jump`, `2×`) |
| `msl_schur_solve_tile` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Template `<KTile>` solver Schur `2x2` simétrico compactado + fallback `2r x 2r` para `Cayley–Woodbury` (`2×`: `KTile=24` & `KTile=8`) |
| `msl_eval_uv_factor` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Avaliador on-the-fly de fatores `(U, V)` base + `MoS` 2-bit (`4×`) |
| `msl_compute_uv_2e_scales_tg` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Normalizador `2^E` de colunas geradoras `(U, V)` em MSL (`2×`) |
| `msl_sci2d_decode_one_block64` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Decodificador único de bloco-64 `SC2DSCAR v2` compartilhado por `gather` e `decode` (`2×`) |
| `msl_sci2d_quant_write_zero_blk` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Emissor unificado de bloco-zero / Gate G0 em `msl_sci2d_quantize_blocks_impl` (`2×`) |
| `MslQuantLutSmem` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Arena SRAM templated `<UseE8>` (`e8_h[256][8]` `4 KiB` vs `d4[256][4]+hn2` `5 KiB`) carregada 1×/TG (`3×`) |
| `MslQuantSmem` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Arena TG persistente templated `<UseE8>` de `msl_sci2d_quantize_blocks_impl` (`3×`) |
| `msl_sci2d_quantize_blocks_impl` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Template único grid-stride persistente Block-64 `<UseE8>` para kernels D4 e E8 (`2×`) |
| `SCAR_MSL_RUIZ_KEY_EXP_BIAS` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Bias `1024` da chave monotônica 32-bit Ruiz 600-décadas (`2×` em MSL: `pass2_amax` + `pass2_finalize`) |
| `SCAR_MSL_RUIZ_KEY_MANT_BITS` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Largura `21u` de mantissa da chave monotônica 32-bit Ruiz (`2×` em MSL: `pass2_amax` + `pass2_finalize`) |
| `SCAR_MSL_RUIZ_KEY_F32_SHIFT` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Shift `2u` FP32->21b da chave monotônica 32-bit Ruiz (`2×` em MSL: `pass2_amax` + `pass2_finalize`) |
| `msl_ruiz_equilibrate_from_exp_mant` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Equilibrador único Ruiz `2^E + FP16` + deadband `[0.25, 4.0]` em MSL (`3×`: `pass1` + `pass2_finalize`) |
| `msl_oblique_is_fast_range` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Guarda única de faixa rápida 48-bit DD vs exata `MslDdExp` no projetor oblíquo (`2×`: tiled-32 & fallback) |
| `msl_oblique_scan_basis_local` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Varredura cooperativa de faixa dinâmica `(u_tilde_j, u_j)` do projetor oblíquo (`2×`: tiled-32 & fallback) |
| `msl_oblique_pass2_elem_fast` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Epílogo Pass-2 48-bit DD templated `<CoeffStride>` do projetor oblíquo (`2×`: tiled-32 & fallback) |
| `msl_oblique_pass2_elem_dd_exp` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Epílogo Pass-2 `MslDdExp` templated `<CoeffStride>` do projetor oblíquo (`2×`: tiled-32 & fallback) |
| `MslObliqueTiledSmem` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Arena TG SRAM templated `<MaxR>` (`r16` `7.69 KiB` / `r64` `22.69 KiB`) do projetor oblíquo (`3×`) |
| `msl_oblique_proj_apply_tiled32_impl` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Template único 32-frame coalescido do projetor oblíquo em MSL (`r16` e `r64`, `2×`) |
| `scar_metal_commit_and_wait_common` | `native/src/metal/scar_metal_loader.h` | Apple Metal ObjC++ | Commit/wait/status `MTLCommandBufferStatusCompleted` único (`5×` em `scar_metal_infer.mm` + `scar_scientific_metal.mm`) |
| `SCAR_MSL_USCAR_SROT_CAP` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Capacidade SRAM `4096u` do buffer `s_rot`/`s_scratch` em `.uscar v2` / `SCache` (`5×` em MSL) |
| `msl_fwht64_load_norm_simd32` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Carga + Rademacher + `FWHT-64` normalizado SIMD32 em tile SRAM (`2×` em `msl_uscar_v2_query_row_o1`) |
| `msl_e8_octad_dot8_generic` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Produto interno de octade `Gosset E8` templated `<SanitizeSrc, SrcPtr>` (`3×` em `msl_uscar_v2_query_row_o1`) |
| `msl_simplex_head_mix_logits_generic` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Misturador SIMD-group 3-âncoras `<ComputeWorldSup, HfPtr>` (`k_head_tsallis15_readout` + `k_gj_readout_step`) |
| `msl_fwht64_tg` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Transformada `FWHT-64` cooperativa em threadgroup (`4×` em MSL) |
| `msl_unscale_bilateral_2e_f32` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Unscale bilateral 0-ULP FP64-equivalente `uint64` puro (`2×` em MSL) |
| `msl_tg_cdf_tile_step` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Passo cooperativo de varredura CDF por tile `Tsallis-1.5 + Noble-8 QMC` (`2×` em MSL: readout + `Ghost-Jump`) |
| `SCAR_METAL_GEMM_DIRECT_N_MAX` | `native/src/metal/scar_metal_loader.h` | Apple Metal ObjC++ | Limiar `64u` de linhas para despacho 2D + pré-estágio 1-TG Zero-Sync em `scar_metal_infer.mm` (`3×`) |
| `SCAR_METAL_ZC_HARD_WIN_CAP_BYTES` | `native/src/metal/scar_metal_loader.h` | Apple Metal ObjC++ | Teto rígido `2 GiB` por janela `MTLBuffer bytesNoCopy` multi-janela `mmap` (`7×`) |
| `SCAR_METAL_ZC_MAX_WINDOWS` | `native/src/metal/scar_metal_loader.h` | Apple Metal ObjC++ | Teto anti-DoS `4096u` de janelas `MTLBuffer` por arquivo mapeado (`3×`) |
| `SCAR_METAL_MOE_MAX_POOLS` | `native/src/metal/scar_metal_loader.h` | Apple Metal ObjC++ | Teto canônico `4u` de buffers de pool GPU Multi-Pool S3-FIFO MoE (`<= 4 × 2 GiB`) |
| `scar_metal_clamped_tg` | `native/src/metal/scar_metal_loader.h` | Apple Metal ObjC++ | Clamp portátil de `want` threads/TG ao múltiplo de `threadExecutionWidth <= maxTotalThreadsPerThreadgroup` (`scar_metal_loader.h` + `scar_qw4_metal.mm`) |
| `scar_metal_clamped_tg_256` | `native/src/metal/scar_metal_loader.h` | Apple Metal ObjC++ | Clamp portátil de `SCAR_GPU_1D_BLOCK_256` delegando a `scar_metal_clamped_tg` (`19×`) |
| `scar_metal_encode_stage_common` | `native/src/metal/scar_metal_loader.h` | Apple Metal ObjC++ | Codificador único 1D/2D de estágio de pipeline com offsets explícitos (`16×` em `scar_metal_loader.h` + `scar_scientific_metal.mm`) |
| `scar_metal_encode_oblique_proj_into` | `native/src/metal/scar_metal_loader.h` | Apple Metal ObjC++ | Encoder Zero-Sync do projetor oblíquo `Behrens–Scharf`/`GoldenSlice` em `MTLComputeCommandEncoder` existente (`6×`) |
| `ScarMetalZcSpan` | `native/src/metal/scar_metal_loader.h` | Apple Metal ObjC++ | Descritor de intervalo `(off, len)` para fatiamento multi-janela sem partir tensores (`11×`) |
| `ScarMetalZcWindow` | `native/src/metal/scar_metal_loader.h` | Apple Metal ObjC++ | Janela `16 KiB`-alinhada `[start_off, end_off)` + `__strong id<MTLBuffer>` Zero-Copy (`7×`) |
| `ScarMetalZeroCopyFile` | `native/src/metal/scar_metal_loader.h` | Apple Metal ObjC++ | Contêiner RAII ARC-safe de `mmap` multi-janela `<= min(maxBufferLength/2, 2 GiB)` (`17×`) |
| `scar_metal_zc_default_window_cap` | `native/src/metal/scar_metal_loader.h` | Apple Metal ObjC++ | Fonte única do teto padrão de janela `min(maxBufferLength/2, 2 GiB)` alinhado a `page_sz` (`4×`) |
| `scar_metal_parse_env_u64_strict` | `native/src/metal/scar_metal_loader.h` | Apple Metal ObjC++ | Parser estrito fail-closed (somente dígitos, `1`/`0`/`-1`) de variáveis de ambiente `uint64_t` (`SCAR_METAL_ZC_WINDOW_BYTES` + `SCAR_METAL_MOE_LRU_*`) |
| `scar_metal_zc_parse_env_window_bytes` | `native/src/metal/scar_metal_loader.h` | Apple Metal ObjC++ | Parser estrito (somente dígitos, fail-closed) do override `SCAR_METAL_ZC_WINDOW_BYTES` (`6×`) |
| `scar_metal_zc_mmap_open` | `native/src/metal/scar_metal_loader.h` | Apple Metal ObjC++ | Abertura `mmap` preservando `MAP_SHARED` (`.uscar v2` GDPR/RRR) e `scar_mmap_open` (`5×`) |
| `scar_metal_zc_attach_single_window` | `native/src/metal/scar_metal_loader.h` | Apple Metal ObjC++ | Anexo monolítico Zero-Copy `<= maxBufferLength` para `.uscar v2` e arquivos pequenos (`4×`) |
| `scar_metal_zc_attach_windows_ex` | `native/src/metal/scar_metal_loader.h` | Apple Metal ObjC++ | Empacotador multi-janela Zero-Copy `16 KiB`-alinhado com `max_gap_bytes` (esparso seletivo sem cruzar lacunas de slabs MoE ou legado `SIZE_MAX`) |
| `scar_metal_zc_attach_windows` | `native/src/metal/scar_metal_loader.h` | Apple Metal ObjC++ | Empacotador guloso `16 KiB`-alinhado de janelas `MTLBuffer` sem partir descritores (`4×`, delega a `scar_metal_zc_attach_windows_ex(..., SIZE_MAX)`) |
| `scar_metal_zc_resolve` | `native/src/metal/scar_metal_loader.h` | Apple Metal ObjC++ | Resolvedor $\mathcal{O}(\log W)$ `lower_bound` overflow-safe `(byte_off, byte_len) -> (MTLBuffer, rel_off)` (`10×`) |
| `msl_e8_gemm_n_active` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Contador único de linhas ativas por `tier_slot` compartilhado pelos 3 kernels GEMM `E8+Ternário` (`4×`) |
| `msl_e8_gemm_load_e8_lut_tg` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Carga cooperativa da LUT canônica `E8` em `half4` SRAM (`stride=3`, `3×` em MSL: fundido + pré-estagiado) |
| `msl_e8_gemm_row_2e_prep` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Preparador FTZ-imune `2^E` de linha sanitizando `NaN`/`±Inf` antes do `uint` bit-max (`3×` em MSL: fundido + pré-estágio) |
| `msl_e8_gemm_fwht64_tile_tg` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Template único `<EmitHalf>` `FWHT-64` por tile + normalização `2^E` por bloco-64 em `half2` (`3×` em MSL) |
| `msl_e8_gemm_a_tern_accum_tg` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Template único `<ZPtr>` acumulador `A_tern @ s_xrot` (SRAM `s_ztern` + device `pre_ztern`, `3×` em MSL) |
| `msl_e8_gemm_b_tern_accum_tile` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Epílogo único `B_tern @ s_ztern` compartilhado por GEMM fundido e consumidor pré-estagiado (`3×` em MSL) |
| `msl_unit64_simd_pair` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Normalização `unit_2e` 64-dim em 1 SIMD group (`0 B` SRAM, extreme-safe, `5×` em `SCache MH` / `inner WY` / `Ghost-Jump`) |
| `msl_tg_tsallis15_select_qmc_generic` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Template único `<ProbsPtr>` seletor cooperativo `Tsallis-1.5 + Noble-8 QMC` (`device` full-vocab + `threadgroup` SRAM em `k_qw4_tsallis15_stage3`) |
| `msl_tg_tsallis15_select_qmc_u32` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Wrapper `device const float*` sobre `msl_tg_tsallis15_select_qmc_generic` (`k_head_tsallis15_readout` + fallback `k_qw4_tsallis15_stage3`) |
| `msl_qw4_rms_norm_2e_generic` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Template único `<IsDevice, InPtr, OutPtr>` RMS norm `2^E` bit-level FTZ-imune sem `eps` (`5×` nos kernels `k_qw4_*`) |
| `msl_qw4_bits_is_pos_finite` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Predicado bit-level `uint` positivo finito imune a AGX FTZ em subnormais `1e-42f` (`3×` em `k_qw4_embed_lookup` + `k_qw4_block_gemv`) |
| `msl_qw4_bits_is_nonzero_finite` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Predicado bit-level `uint` não-zero finito imune a AGX FTZ em subnormais `1e-42f` (`4×` em `k_qw4_embed_lookup` + `k_qw4_block_gemv`) |
| `msl_qw4_block_scale_bits` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Leitor bit-level `uint` de escala de bloco FP16/FP32 preservando subnormais `1e-42f` (`3×` em `k_qw4_embed_lookup` + `k_qw4_block_gemv`) |
| `msl_qw4_fma_2e_bits` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Acumulador FMA `2^E` bit-level FTZ-imune `(au, bu) -> (acc_m, acc_e)` contra `(+Inf)+(-Inf)=NaN` e subnormais `1e-42f` (`9×` nos kernels `k_qw4_*`) |
| `msl_qw4_unit_row_2e_generic` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Template único `<IsDevice, SatL2 = false, VecPtr>` normalização unitária `2^E` bit-level FTZ-imune + saturação esférica opcional `SatL2` (`11×` em `k_qw4_deltanet_recur*` + `k_qw4_scache_mh_{update,recall}`) |
| `msl_qw4_resolve_gemv_slot` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Resolvedor indireto de slot + multi-pool (`blob_base0..3` por `sl.pool_idx & 3u`) compartilhado pelos kernels GEMV/GEMM Qw4 (`prep_tiles`/`prep_tiles_blk64`/`prep_scar`/`block_gemv`/`block_gemm`) |
| `msl_qw4_f16x4_to_f32x4_finite` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Conversão vetorial `ushort4` FP16 -> `float4` finito com máscara NaN/Inf (`k_qw4_raw_f16_gemv` + `k_qw4_raw_f16_gemm`) |
| `msl_qw4_int4_unpack16_u2` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Desempacotador `INT4_BLK64` 16-nibbles via `uint2` + `extract_bits` compartilhado por `msl_qw4_int4_dot16_u2` (`k_qw4_block_gemv`) e `k_qw4_block_gemm` |
| `msl_qw4_raw_f16_epilogue` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Epílogo de soma `2^E` (`alpha`) + portas racionais $C^1$ (`raw`/`c1_logistic`/`c1_x_logistic`/`2*c1_logistic`) compartilhado por `k_qw4_raw_f16_gemv` e `k_qw4_raw_f16_gemm` |
| `msl_qw4_deltanet_gate_params` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Cálculo exato `2^E` dos gates `(g_decay, beta)` de `Gated DeltaNet` compartilhado por `k_qw4_deltanet_recur` e `k_qw4_deltanet_recur_batch` |
| `msl_qw4_so2_rotate_head_generic` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Template único de rotação planar `SO(2)` de cabeça (`device`/`threadgroup`) compartilhado por `k_qw4_scache_mh_update` e `k_qw4_scache_mh_recall` |
| `msl_qw4_prep_tile_elem_2e` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Pré-escalonamento `2^E` de coluna compartilhado por `k_qw4_gemv_prep_tiles` e `k_qw4_gemv_prep_tiles_blk64` (Wave B1) |
| `msl_qw4_scan_tile_e_span` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Varredura SIMD32 única de amplitude `tile_e <= 64` + `SCAR_SCI2D_SUBFLAG_FP16_SCALES` compartilhada por `k_qw4_block_gemv` e `k_qw4_block_gemm` (Wave B1) |
| `msl_qw4_block_accum_2e` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Acumulador exato lento `2^E` por bloco compartilhado por `msl_qw4_block_accum_hybrid` em `k_qw4_block_gemv` e `k_qw4_block_gemm` (Wave B1) |
| `msl_qw4_f16_to_f32_finite` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Conversão escalar hardware `ushort` FP16 -> `float` finito (zera NaN/Inf, fallback subnormal AGX-FTZ-seguro, Wave B2, `12×` nos kernels `k_qw4_*`) |
| `msl_qw4_fwht_inv_sqrt` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Fator de normalização FWHT-64/512/1024 compartilhado por `msl_qw4_fwht_pow2_tg` e estágio final fundido de `k_qw4_gemv_prep_tiles` (Wave B2) |
| `msl_qw4_int4_dot16_u2` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Produto escalar `INT4_BLK64` 16-elementos via `msl_qw4_int4_unpack16_u2` (`r0` + `r1` em `k_qw4_block_gemv`, Wave B2) |
| `msl_qw4_block_accum_hybrid` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Acumulador híbrido normal-range fast-path / fallback Law-7 `2^E` com `t_scale` pré-calculado compartilhado por `k_qw4_block_gemv` e `k_qw4_block_gemm` (Wave B1/B2) |
| `msl_qw4_merge_fast_acc_2e` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Redução única `simd_sum(fast_acc)` + fusão em `(lane_m, lane_e)` apenas na `lane == 0u` compartilhada por `k_qw4_block_gemv` (`r0`/`r1`) e `k_qw4_block_gemm` (Wave B2) |
| `msl_qw4_block_finalize_row_2e` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Finalizador único de linha/token `fast_only` / `2^E` + `msl_unscale_bilateral_2e_f32` compartilhado por `k_qw4_block_gemv` e `k_qw4_block_gemm` (Wave B1) |
| `msl_qw4_f32x4_is_fast_normal` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Predicado vetorial único de faixa normal `|x| ∈ {0} ∪ [2^-40, 2^40]` compartilhado por `msl_qw4_simd32_dot_2e_tg_dev`, `msl_qw4_raw_f16_vec4_chunk_step`, `k_qw4_raw_f16_gemv`, `k_qw4_raw_f16_gemm` e `k_qw4_scache_mh_update` (Wave B2/B3) |
| `msl_qw4_raw_f16_vec4_chunk_step` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Passo híbrido 128-col normal-range / Law-7 `2^E` (usando `simd_min`, zero `simd_all`) compartilhado por `k_qw4_raw_f16_gemv` e `k_qw4_raw_f16_gemm` (Wave B1/B2) |
| `msl_qw4_raw_f16_vec4_finalize` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Finalizador único de fusão `fast_acc + (row_m, row_e)` compartilhado por `k_qw4_raw_f16_gemv` e `k_qw4_raw_f16_gemm` (Wave B1) |
| `msl_qw4_fold_mean_2e` | `native/src/metal/scar_infer_shaders.metal` | Apple Metal MSL | Média dobrada `2^E` FTZ-imune (`msl_qw4_fma_2e_bits` + `msl_ldexp_2e_ftz_safe`) compartilhada por `k_qw4_scache_mh_update` e `k_qw4_elem_op` `mode==8u` (Wave D1) |

### Estado 2 — Uso Único (`<= 1` uso direto ou `1` TU local, Alvo de Promoção Definido)
| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `msl_solve_rxr` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (template `<KTile>` solver linear `r x r` com guarda NaN em threadgroup, `1×` em `msl_schur_solve_tile`) |
| `MslGhostPenalizedView` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (view indexável para bisseção unificada `msl_tsallis15_bisect_tau_generic` em `msl_tg_ghost_select_qmc_penalized_u32`) |
| `msl_tg_ghost_select_qmc_penalized_u32` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (`1×` em `k_gj_readout_step`; promover no 2º consumidor MSL) |
| `msl_tsallis15_prob_at_generic` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (`1×` em `msl_reflex_score_and_surprise_generic`) |
| `msl_safe_state_dot_dev` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (produto interno cooperativo 1-pass `2^E`-seguro em device, `1×` em `msl_uscar_v2_query_row_o1`) |
| `capture_uscar_verified_state` | `native/src/metal/scar_metal_infer.mm` | Já em `scar_metal_infer.mm` (helper local `2×` que captura `UScarHeaderV2` + `fstat` `ino/size/mtime/ctime` após verificação Law-1) |
| `msl_sci2d_quant_eval_cand64` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (`1×` em `msl_sci2d_quantize_blocks_impl`; promover no 2º consumidor MSL) |
| `SCAR_MSL_RUIZ_KEY_EXP_MAX` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (`2047`, `1×` em `scar_metal_sci2d_enc_ruiz_pass2_amax_kernel`) |
| `SCAR_MSL_RUIZ_KEY_MANT_MASK` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (`0x1FFFFFu`, `1×` em `scar_metal_sci2d_enc_ruiz_pass2_finalize_kernel`) |
| `msl_sci2d_frexp_prod_f32` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (split `frexp` FTZ-imune `(v_lat * bscale) -> (m, e)`, `2×` local em `decode_one_block64` & `enc_rec_bits`) |
| `ScarMetalWorkspaceLayout` | `native/src/metal/scar_metal_infer.mm` | `native/src/metal/scar_metal_loader.h` (se `scar_scientific_metal.mm` compartilhar layout de sequência) |
| `scar_metal_compute_ws_layout` | `native/src/metal/scar_metal_infer.mm` | `native/src/metal/scar_metal_loader.h` (se `scar_scientific_metal.mm` compartilhar layout de sequência) |
| `msl_e8_octad4_dot_h4` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (FMA `half4` por octade com promoção imediata `float4`, `1×` em `k_e8_fwht64_ternary_gemm_pre`; promover no 2º consumidor MSL) |
| `scar_metal_runtime_allocated_bytes` | `native/src/metal/scar_metal_infer.mm` | `native/src/metal/scar_metal_loader.h` (subtração saturante `currentAllocatedSize - total_window_bytes` para teto `1.5 GiB` de buffers ativos, `8×` local em `scar_metal_infer.mm`) |
| `kMetalBusArenaMagic` | `native/src/metal/scar_metal_infer.mm` | `native/src/metal/scar_metal_loader.h` (constante magic `0x534341524D544C31ULL` (`"SCARMTL1"`) da arena `ScarBusStateO1` Metal, `3×` local) |
| `kSciMetalKernelNames` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (tabela única dos 20 nomes de kernels científicos Metal, local em `scar_scientific_metal.mm`) |
| `kSciMetalKernelCount` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (contagem derivável `sizeof(kSciMetalKernelNames)/sizeof(...)` = `20`, local em `scar_scientific_metal.mm`) |
| `kMetalSciGridStrideCap` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (teto `512u` de threadgroups persistentes grid-stride Metal, local em `scar_scientific_metal.mm`) |
| `metal_sci_grid1d_cap` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (clamp 1D a `kMetalSciGridStrideCap`, `3×` local em `scar_scientific_metal.mm`) |
| `metal_sci_quant_pso` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (seletor `pso_quant_e8`/`pso_quant` por `codec_mode`, `2×` local em `scar_scientific_metal.mm`) |
| `bind_or_copy_blob_view_buf` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (binding Zero-Copy/copy seguro de `ScarBlockViewV6`, `2×` local em `scar_scientific_metal.mm`) |
| `bind_or_stage_mtl_buffer` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (binding unificado RO/RW Zero-Copy/staging seguro em Metal, `20×` local em `scar_scientific_metal.mm`) |
| `commit_metal_sci_cmd` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (commit/wait/verificação fail-closed único de `MTLCommandBuffer` científico, `5×` local em `scar_scientific_metal.mm`) |
| `dispatch_metal_sci_grid` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (helper single-command-buffer 2D de despacho científico em Metal, `2×` local em `scar_scientific_metal.mm`) |
| `dispatch_metal_sci_1d` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (helper single-command-buffer 1D delegando a `dispatch_metal_sci_grid`, `3×` local em `scar_scientific_metal.mm`) |
| `encode_metal_sci2d_decode_into` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (encadeamento de decode `SC2DSCAR v2` em `MTLCommandBuffer` compartilhado para 2D/3D/SZR6, `3×` local em `scar_scientific_metal.mm`) |
| `encode_metal_nd_decode_into` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (encadeamento de decode 3D `SCARNDv1` em `MTLCommandBuffer` compartilhado para 3D/SZR6, `2×` local em `scar_scientific_metal.mm`) |
| `metal_sci2d_encode_r0_fast` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (hook Metal Zero-Copy 1-command-buffer de encode `SC2DSCAR v2 r=0`, `1×` local em `scar_scientific_metal.mm`) |
| `metal_sci2d_quantize_padded_2d` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (hook Metal de quantização Block-64 `r>0` sobre `scar_sci2d_{pack,unpack}_padded64_*`, `1×` local em `scar_scientific_metal.mm`) |
| `metal_nd_gram_3d_hook` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (hook Metal `MslDdExp` de Gram espectral 3D `SCARNDv1`, `1×` local em `scar_scientific_metal.mm`) |
| `metal_nd_project_3d_hook` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (hook Metal de projeção Tucker 3D `SCARNDv1`, `1×` local em `scar_scientific_metal.mm`) |
| `metal_nd_encode_2d_hook` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (hook Metal de encode 2D de eigenmaps 3D `SCARNDv1`, `1×` local em `scar_scientific_metal.mm`) |
| `metal_nd_decode_2d_hook` | `native/src/metal/scar_scientific_metal.mm` | `native/src/metal/scar_metal_loader.h` (hook Metal de decode 2D de eigenmaps 3D `SCARNDv1`, `1×` local em `scar_scientific_metal.mm`) |
| `k_qw4_embed_lookup` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (kernel O(1) de lookup `embed_tokens` `SC2DSCAR v2` replicado em `h_state`, ligado em `scar_qw4_metal.mm`) |
| `k_qw4_gemv_prep_tiles` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (kernel de pré-escalonamento `2^E` por tile + adjunto ortogonal `FWHT-64/512/1024`, ligado em `scar_qw4_metal.mm`) |
| `k_qw4_gemv_prep_tiles_blk64` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (kernel Wave B1 zero-SRAM zero-barreira 1-SIMDgroup/tile para `INT4_BLK64` sem FWHT com paridade `0.0-ULP`, ligado em `scar_qw4_metal.mm`) |
| `k_qw4_gemv_prep_scar` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (kernel de pré-cálculo `z_scar` + `ref_e` para `2-bit`/`INT4_SCAR`, ligado em `scar_qw4_metal.mm`) |
| `k_qw4_block_gemv` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (kernel Wave B2 grid-stride 8-linhas/TG `2` linhas/SG com `tile_scale[8]` hoisted + cache SRAM `INT4_SCAR` + merge `lane 0`, ligado em `scar_qw4_metal.mm`) |
| `k_qw4_raw_f16_gemv` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (kernel Wave B2 8-linhas/TG `2` linhas/SG de matvec FP16 bruto com pré-checagem normal-range por TG, ligado em `scar_qw4_metal.mm`) |
| `k_qw4_moe_route_tsallis15` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (kernel GPU-only de roteamento MoE Top-K `<= 8` com `Tsallis-1.5` esparso, ligado em `scar_qw4_metal.mm`) |
| `k_qw4_deltanet_conv` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (kernel de conv1d circular depthwise + porta racional $C^1$ DeltaNet, ligado em `scar_qw4_metal.mm`) |
| `k_qw4_deltanet_recur` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (kernel de recorrência matricial $\mathcal{O}(1)$ DeltaNet + `2^E` RMS zero-`eps`, ligado em `scar_qw4_metal.mm`) |
| `k_qw4_scache_mh_update` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (estágio 6a 1-TG de atualização `SCache MH` $\mathcal{O}(1)$: normas `2^E`, `W_fast` hoisted, stash de evicção, anel, `qu_D` condicional, ligado em `scar_qw4_metal.mm`) |
| `k_qw4_scache_mh_biorth_update` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (estágio 6b multi-TG `Grid=(n_kv,1,1)` de admissão SIMD sem barreiras + Schur–Woodbury $\mathcal{O}(M^2+M\cdot d)$ + refresh Cholesky em `scar_qw4_metal.mm`, Wave B3) |
| `k_qw4_scache_mh_recall` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (estágio 6c multi-TG `Grid=(n_q,1,1)` de recall GQA paralelo com 8 SIMDgroups + `msl_qw4_simd32_dot_2e_tg_dev` híbrido `float4` + compactação esparsa `Tsallis-1.5`, ligado em `scar_qw4_metal.mm`) |
| `k_qw4_engram_fuse` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (kernel de fusão Layer-1 PLE/Engram `SCARENG1` com conv1d + porta $C^1$, ligado em `scar_qw4_metal.mm`) |
| `k_qw4_elem_op` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (kernel unificado de `2^E` RMS, porta $C^1$, residual, acumulação MoE e acabamento SCache, ligado em `scar_qw4_metal.mm`) |
| `k_qw4_tsallis15_stage1` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (estágio 1 paralelo `64-TG` do sampler `Tsallis-1.5`: `any_finite` pré-sanitize, `inv_temp`, anti-loop exato via bloom SRAM, `zmax`, ligado em `scar_qw4_metal.mm`) |
| `k_qw4_tsallis15_stage2` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (estágio 2 paralelo `64-TG` de filtro exato `(z - zmax) >= -2.0001f` para suporte `Tsallis-1.5`, ligado em `scar_qw4_metal.mm`) |
| `k_qw4_tsallis15_stage3` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (estágio 3 de readout `Tsallis-1.5` + sort bitônico ascendente em SRAM + vácuo `0xFFFFFFFFu` + `Noble-8 QMC` + fallback full-vocab, ligado em `scar_qw4_metal.mm`) |
| `k_qw4_block_gemm` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (kernel Wave C/B2 `4 rows x TM=8 tokens/TG` register-diet reutilizando pesos `SC2DSCAR v2` com caminho híbrido normal/`2^E` por token, ligado em `scar_qw4_metal.mm`) |
| `k_qw4_raw_f16_gemm` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (kernel Wave C/B2 `4 rows x TM=8 tokens/TG` FP16 bruto com bitmask `x_norm_mask` por token e `y_stride`, ligado em `scar_qw4_metal.mm`) |
| `k_qw4_moe_group_sort` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (kernel Wave C/B2 100% GPU-side sort bitônico SRAM `4 KiB` `<= 1024` atribuições MoE com `SCAR_QW4_MOE_SORT_EID_SHIFT=10` + guarda `eid < 4M` + `ScarGpuIndirectArgs[7]`, ligado em `scar_qw4_metal.mm`) |
| `k_qw4_deltanet_recur_batch` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (kernel Wave C/B2 `Gated DeltaNet` em lote `B <= 128` residente em SRAM `20.875 KiB <= 32 KiB`, ligado em `scar_qw4_metal.mm`) |
| `msl_qw4_biorth_parallel_chol_trsm` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (Cholesky right-looking paralelo `b_stride=bmax` + fast-path DD Lei 7 + TRSM in-place em `ginv_h` + unicidade LOO Behrens–Scharf, `1×` em `k_qw4_scache_mh_biorth_update`) |
| `msl_qw4_biorth_woodbury_update` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (atualização incremental Schur–Woodbury $\mathcal{O}(M^2+M\cdot d)$ de $G^{-1}$ bit-simétrica e polos duais $P$ para append/replace com deltas DD e guardas fail-closed, `1×` em `k_qw4_scache_mh_biorth_update`, Wave B3) |
| `msl_qw4_simd32_dot_2e_tg_dev` | `native/src/metal/scar_infer_shaders.metal` | Já em `scar_infer_shaders.metal` (produto interno SIMD32 híbrido normal-range `float4` Lei 7/8 / exato `2^E` `threadgroup x device`, `1×` no loop unificado de `k_qw4_scache_mh_recall`, Wave B3) |
| `qw4_row_tgs` | `native/src/metal/scar_qw4_metal.mm` | `native/src/metal/scar_metal_loader.h` (cálculo overflow-safe único de `row_tgs` para `SCAR_QW4_GEMV_ROWS_PER_TG`/`SCAR_QW4_GEMM_ROWS_PER_TG`, `9×` local em `scar_qw4_metal.mm`) |
| `qw4_drain_cb` | `native/src/metal/scar_qw4_metal.mm` | `native/src/metal/scar_metal_loader.h` (drenagem fail-closed ARC-safe de `MTLCommandBuffer` com guarda `NotEnqueued`, local em `scar_qw4_metal.mm`) |
| `qw4_gp_can_use_prep_blk64` | `native/src/metal/scar_qw4_metal.mm` | `native/src/metal/scar_metal_loader.h` (predicado de elegibilidade `INT4_BLK64` non-FWHT para `k_qw4_gemv_prep_tiles_blk64`, local em `scar_qw4_metal.mm`) |
| `qw4_prep_blk64_params` | `native/src/metal/scar_qw4_metal.mm` | `native/src/metal/scar_metal_loader.h` (geometria `tg_size`/`grid_x` segura para `k_qw4_gemv_prep_tiles_blk64`, local em `scar_qw4_metal.mm`) |
| `qw4_encode_prep_tiles_dispatch` | `native/src/metal/scar_qw4_metal.mm` | `native/src/metal/scar_metal_loader.h` (encoder único de prep-tiles blk64/fallback nos 5 pontos de despacho, local em `scar_qw4_metal.mm`) |
| `qw4_encode_moe_decode_wave` | `native/src/metal/scar_qw4_metal.mm` | `native/src/metal/scar_metal_loader.h` (encoder único de onda MoE decode `gate_up -> elem_op -> down @ exp_out_off`, `4×` local em `scar_qw4_metal.mm`) |
| `qw4_commit_and_wait_moe_shared_event` | `native/src/metal/scar_qw4_metal.mm` | `native/src/metal/scar_metal_loader.h` (helper único de overlap `MTLSharedEvent` com spin-yield Law-10 + fence acquire + fallback `notifyListener`, `2×` local em `scar_qw4_metal.mm`) |
| `qw4_populate_moe_wave_staging` | `native/src/metal/scar_qw4_metal.mm` | `native/src/metal/scar_metal_loader.h` (preenchedor único de staging MoE double-buffered `[0/1]`, local em `scar_qw4_metal.mm`) |
| `qw4_metal_post_load_state_cleanup` | `native/src/metal/scar_qw4_metal.mm` | `native/src/metal/scar_metal_loader.h` (helper único pós-`load_state_{mem,file}` zerando `d_h_state`, `sc_biorth_ginv` e `sc_drain_*` com higiene GDPR, `2×` local em `scar_qw4_metal.mm`, Wave B3/D1) |
| `qw4_metal_clear_drain_ring` | `native/src/metal/scar_qw4_metal.mm` | `native/src/metal/scar_metal_loader.h` (zeroização GDPR de `sc_drain_buf`/`sc_drain_meta` no anchor, local em `scar_qw4_metal.mm`, Wave D1) |
| `qw4_metal_refresh_uscar_hdr` | `native/src/metal/scar_qw4_metal.mm` | `native/src/metal/scar_metal_loader.h` (coerência CRC32 de `eng->uscar_hdr` pós-mutação `MAP_SHARED`, local em `scar_qw4_metal.mm`, Wave D1) |

### Estado 3 — Dívida DRY Aberta
- **0 itens.**
