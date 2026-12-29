# Catálogo DRY — Codec (Paper 1/1b) — `scar_scientific_codec.h`, `scar_physics_lab.h` & `scar_codec_shaders.metal`

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `CODEC`** · **`91` Estado 1 + `17` Estado 2 = `108` símbolos (`0` Estado 3)**

### Estado 1 — Canônico Compartilhado (`>= 2` usos ativos)

| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `MslDdExp` | `native/src/codec/metal/scar_codec_shaders.metal` | MSL | Tipo *double-float* normalizado + expoente 32-bit `(v.x+v.y)*2^e` FTZ/overflow-imune |
| `msl_dd_exp_norm` | `native/src/codec/metal/scar_codec_shaders.metal` | MSL | Normalizador `MslDdExp` `\|v.x\| in [0.5, 1.0)` (`3×` em MSL) |
| `msl_dd_exp_mul_f32` | `native/src/codec/metal/scar_codec_shaders.metal` | MSL | Produto exato FTZ/overflow-imune `float * float -> MslDdExp` |
| `msl_dd_exp_mul_dd` | `native/src/codec/metal/scar_codec_shaders.metal` | MSL | Produto exato `MslDdExp * float -> MslDdExp` |
| `msl_dd_exp_add` | `native/src/codec/metal/scar_codec_shaders.metal` | MSL | Soma 48-bit normalizada `MslDdExp + MslDdExp` |
| `msl_dd_exp_to_f32_bits` | `native/src/codec/metal/scar_codec_shaders.metal` | MSL | Conversor final FTZ-imune `MslDdExp -> uint` FP32 bits |
| `msl_tg_reduce_sum_dd_exp` | `native/src/codec/metal/scar_codec_shaders.metal` | MSL | Redução cooperativa SIMD `MslDdExp` (`96 B` SRAM, `2` barreiras; `2×` em MSL: `oblique_proj` + `nd_gram`) |
| `SCAR_MSL_ND_FLAG_HUGE` | `native/src/codec/metal/scar_codec_shaders.metal` | MSL | Bit `1u` de magnitude `> 2^+16` no rastreamento de faixa dinâmica 3D Tucker MSL |
| `SCAR_MSL_ND_FLAG_TINY` | `native/src/codec/metal/scar_codec_shaders.metal` | MSL | Bit `2u` de magnitude `0 < \|v\| < 2^-40` no rastreamento de faixa dinâmica 3D Tucker MSL |
| `msl_nd_range_flags_f32` | `native/src/codec/metal/scar_codec_shaders.metal` | MSL | Classificador único de bits `{HUGE, TINY}` (`2^+16` / `2^-40`) para prova algébrica 0-FTZ em `nd_synth_3d` & `nd_project_3d` |
| `msl_nd_needs_dd_exp_fallback` | `native/src/codec/metal/scar_codec_shaders.metal` | MSL | Predicado único de fallback `MslDdExp` (`HUGE || (TINY && \|res\| < 2^-40)`) em `nd_synth_3d` & `nd_project_3d` |
| `msl_szr6_store_scalar` | `native/src/codec/metal/scar_codec_shaders.metal` | MSL | Gravador escalar unificado por largura `{1,2,4,8}` + `scar_core_maybe_bswap*` em `SZR6 v2` unpack & patch MSL |
| `msl_unscale_bilateral_prod_2e_f32` | `native/src/codec/metal/scar_codec_shaders.metal` | MSL | Unscale bilateral 0-ULP FP64-equivalente `((double)v*bscale*rmq)*cmq*2^(re+ce)` em `uint64` puro |
| `msl_popcnt_lookup` | `native/src/codec/metal/scar_codec_shaders.metal` | MSL | Consulta O(1) de máscara POPCNT 64-bit delegando a `scar_core_popcnt_dir_slot_u64` |
| `SCAR_PNG_MAX_DIM` | `native/include/codec/scar_physics_lab.h` | C11/C++20 | Dimensão máxima (`8192u`) aceita pelo escritor PNG zero-dep `scar_io_write_png_u8` |
| `scar_io_write_png_u8` | `native/include/codec/scar_physics_lab.h` | C11/C++20 | Escritor PNG RFC 2083/1950/1951 zero-dep RGB/RGBA atômico (`O_EXCL` + fail-closed `lstat`) com streaming Adler-32 |
| `scar_oblique_proj_validate_apply_args` | `native/include/codec/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Validador único fail-closed de argumentos de projeção oblíqua |
| `ScarPhysCsBall` | `native/include/codec/scar_scientific_codec.h` | C11 (`libscar_codec`) | Descritor selado Cauchy-Schwarz de bloco imutável com metadados de staleness para `ScarPhysicalSCacheO1` |
| `scar_phys_scache_build_cs_balls` | `native/include/codec/scar_scientific_codec.h` | C11 (`libscar_codec`) | Construtor FP64-exato de bolas Cauchy-Schwarz sobre slots de `ScarPhysicalSCacheO1` |
| `scar_phys_scache_recall_full_tsallis15_pruned_f32` | `native/include/codec/scar_scientific_codec.h` | C11 (`libscar_codec`) | Recall `Tsallis-1.5` `0.0-ULP` com poda Cauchy-Schwarz 0-malloc em `sc->recall_scratch` |
| `scar_sci2d_build_gather_params` | `native/include/codec/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Construtor único de `ScarGpuSci2DGatherParams` (`96B`) para Metal e CUDA |
| `scar_sci2d_validate_block_means_view` | `native/include/codec/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Validador fail-closed de presença, offset canônico 4B-alinhado e bounds de `block_means_f16` |
| `scar_sci2d_validate_gather_args` | `native/include/codec/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Validador fail-closed único dos argumentos de gather O(1) `SC2DSCAR v2` |
| `scar_sci2d_validate_decode_args` | `native/include/codec/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Validador fail-closed único dos argumentos de decode matricial `SC2DSCAR v2` |
| `scar_sci2d_validate_encode_args` | `native/include/codec/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Validador fail-closed único de encode `SC2DSCAR v2` com `scar_byte_ranges_overlap` e bounds `num_blocks*64*4` |
| `scar_sci2d_build_enc_prep_params` | `native/include/codec/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Construtor único de `ScarGpuSci2DEncPrepParams` (`32B`) para Metal e CUDA |
| `scar_sci2d_build_enc_rec_params` | `native/include/codec/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Construtor único de `ScarGpuSci2DEncRecParams` (`32B`) para Metal e CUDA |
| `scar_nd_build_gram_params` | `native/include/codec/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Construtor único de `ScarGpuNdGramParams` (`32B`, via `scar_f32_to_bits`) para Metal e CUDA |
| `scar_sci2d_validate_quant_blocks_args` | `native/include/codec/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Validador fail-closed único dos argumentos de batch quantize GPU |
| `scar_sci2d_build_quant_params` | `native/include/codec/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Construtor único de `ScarGpuSci2DQuantParams` (`32B`) para Metal e CUDA |
| `scar_nd_validate_view_layout` | `native/include/codec/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Validador fail-closed único de layout, bounds e ponteiros canônicos de `ScarNDMmapView` (`O(1)` strip + GPU decode) |
| `scar_nd_validate_decode_args` | `native/include/codec/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Validador fail-closed único de decode GPU 3D `SCARNDv1` delegando a `scar_nd_validate_view_layout` |
| `scar_nd_build_synth_params` | `native/include/codec/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Construtor único de `ScarGpuNdSynthParams` (`48B`, incl. `NAN_FIBER` + `POPCNT_NANMASK`) para Metal e CUDA |
| `scar_nd_validate_project_args` | `native/include/codec/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Validador fail-closed único de projeção Tucker 3D `SCARNDv1` |
| `ScarZarr3GpuDecodePlan` | `native/include/codec/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Plano único de offsets/tamanhos validados de decode GPU `SZR6 v2` |
| `scar_zarr3_nd_prepare_gpu_plan` | `native/include/codec/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Planejador único de offsets `payload/exp2/patches` e `unpack_params` de `SZR6 v2` |
| `scar_zarr3_nd_build_unpack_params` | `native/include/codec/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Construtor único de `ScarGpuSzr6UnpackParams` (`32B`) para Metal e CUDA |
| `scar_metal_sci2d_decode_zerocopy` | `native/include/codec/scar_scientific_codec.h` | C11 / ObjC++ | Decodificador matricial completo `SC2DSCAR v2` Zero-Copy em Apple Metal |
| `scar_metal_sci2d_encode_zerocopy` | `native/include/codec/scar_scientific_codec.h` | C11 / ObjC++ | Codificador matricial completo `SC2DSCAR v2` Zero-Copy em Apple Metal |
| `scar_metal_sci2d_quantize_blocks_zerocopy` | `native/include/codec/scar_scientific_codec.h` | C11 / ObjC++ | Quantizador batch Block-64 `E8`/`D4` Zero-Copy em Apple Metal |
| `scar_metal_nd_decode_zerocopy` | `native/include/codec/scar_scientific_codec.h` | C11 / ObjC++ | Decodificador 3D `SCARNDv1` Zero-Copy (single-command-buffer) em Apple Metal |
| `scar_metal_nd_encode_zerocopy` | `native/include/codec/scar_scientific_codec.h` | C11 / ObjC++ | Codificador 3D `SCARNDv1` Zero-Copy (Gram + Tucker + 2D GPU) em Apple Metal |
| `scar_metal_nd_project_3d_zerocopy` | `native/include/codec/scar_scientific_codec.h` | C11 / ObjC++ | Projeção espectral Tucker 3D `SCARNDv1` Zero-Copy em Apple Metal |
| `scar_metal_zarr3_nd_decode_contig_zerocopy` | `native/include/codec/scar_scientific_codec.h` | C11 / ObjC++ | Decodificador contíguo 14-dtype `SZR6 v2` Zero-Copy (single-command-buffer) em Apple Metal |
| `scar_cuda_sci2d_decode_async` | `native/include/codec/scar_scientific_codec.h` | C/C++/CUDA | Decodificador matricial `SC2DSCAR v2` assíncrono Zero-Sync em CUDA (`nd_decode` + `nd_encode` + overlay `scar_b2b`) |
| `scar_cuda_sci2d_quantize_blocks_async` | `native/include/codec/scar_scientific_codec.h` | C/C++/CUDA | Quantizador batch Block-64 `E8`/`D4` assíncrono Zero-Sync em CUDA (`encode_core_async` + `quantize_padded_2d` + overlay `scar_b2b`) |
| `scar_cuda_nd_decode_async` | `native/include/codec/scar_scientific_codec.h` | C/C++/CUDA | Decodificador 3D `SCARNDv1` assíncrono Zero-Sync em CUDA (`scar_cuda_zarr3_nd_decode_contig_async` + overlay `scar_b2b`) |
| `scar_cuda_nd_project_3d_async` | `native/include/codec/scar_scientific_codec.h` | C/C++/CUDA | Projeção espectral Tucker 3D `SCARNDv1` assíncrona Zero-Sync em CUDA (`cuda_nd_project_3d_hook` + overlay `scar_b2b`) |
| `scar_cuda_sci2d_encode_to_buf` | `native/include/codec/scar_scientific_codec.h` | C/C++/CUDA | Codificador matricial completo `SC2DSCAR v2` em GPU CUDA (`cuda_nd_encode_2d_hook` + overlay `scar_b2b`) |
| `ScarCudaSci2DEncCoreOut` | `native/include/codec/scar_scientific_codec.h` | C11 / CUDA | Estrutura de saída device Zero-Sync de `scar_cuda_sci2d_encode_core_async` (`scar_scientific_cuda.cu` + overlay `scar_b2b`) |
| `scar_cuda_sci2d_encode_core_async` | `native/include/codec/scar_scientific_codec.h` | C11 / CUDA | Núcleo device-to-device 100% Zero-Sync `SC2DSCAR v2 r=0` em CUDA (`scar_scientific_cuda.cu` + overlay `scar_b2b`) |
| `ScarSci2DPrecomputedSpec` | `native/include/codec/scar_scientific_codec.h` | C/C++ | Especificação de empacotamento estendido `SC2DSCAR v2` (`E8-MS`/`INT4-B64`/`FWHT-Wide`/`COL_SPIKE`) |
| `scar_fwht_wide_inplace_f32` | `native/include/codec/scar_scientific_codec.h` | C/C++ | Transformada `FWHT-512`/`FWHT-1024` ortogonal com pré-escala `2^E` (`±FLT_MAX`/subnormais) |
| `scar_sci2d_pack_precomputed_to_buf` | `native/include/codec/scar_scientific_codec.h` | C/C++ | Empacotador fail-closed Law-1 de blobs `SC2DSCAR v2` pré-quantizados com auto-validação |
| `ScarSci2DExtConfig` | `native/include/codec/scar_scientific_codec.h` | C/C++ | Configuração estendida `SC2DSCAR v2` (`E8-MS`/`INT4-B64`/`FWHT-Wide`/`INT4_SCAR`/`COL_SPIKE_FP16`) |
| `scar_sci2d_default_ext_config` | `native/include/codec/scar_scientific_codec.h` | C/C++ | Inicializador canônico de `ScarSci2DExtConfig` |
| `scar_sci2d_encode_extended_to_buf` | `native/include/codec/scar_scientific_codec.h` | C/C++ | Codificador estendido streaming `SC2DSCAR v2` com Ruiz FP64, `FWHT-Wide`, `COL_SPIKE_FP16` e `INT4_SCAR` |
| `scar_sci2d_build_block_gemv_params` | `native/include/codec/scar_scientific_codec.h` | C/C++ | Construtor fail-closed de `ScarGpuBlockGemvParams` a partir de `ScarBlockViewV6` |
| `scar_sci2d_is_legacy_v2_mode` | `native/include/codec/scar_scientific_codec.h` | C/C++/CUDA | Guarda fail-closed impedindo kernels GPU legados de lerem modos estendidos |
| `ScarZarrPatchEntryU64` | `native/include/codec/scar_scientific_codec.h` | C/C++/CUDA | Typedef canônico para `ScarGpuZarrPatchEntryU64` (`16B`, zero struct privada em C99) |
| `msl_sci2d_decode_one_block64` | `native/src/codec/metal/scar_codec_shaders.metal` | MSL | Decodificador único de bloco-64 `SC2DSCAR v2` compartilhado por `gather` e `decode` |
| `msl_sci2d_quant_write_zero_blk` | `native/src/codec/metal/scar_codec_shaders.metal` | MSL | Emissor unificado de bloco-zero / Gate G0 em `msl_sci2d_quantize_blocks_impl` |
| `MslQuantLutSmem` | `native/src/codec/metal/scar_codec_shaders.metal` | MSL | Arena SRAM templated `<UseE8>` (`e8_h[256][8]` `4 KiB` vs `d4[256][4]+hn2` `5 KiB`) carregada 1×/TG |
| `MslQuantSmem` | `native/src/codec/metal/scar_codec_shaders.metal` | MSL | Arena TG persistente templated `<UseE8>` de `msl_sci2d_quantize_blocks_impl` |
| `msl_sci2d_quantize_blocks_impl` | `native/src/codec/metal/scar_codec_shaders.metal` | MSL | Template único grid-stride persistente Block-64 `<UseE8>` para kernels D4 e E8 |
| `SCAR_MSL_RUIZ_KEY_EXP_BIAS` | `native/src/codec/metal/scar_codec_shaders.metal` | MSL | Bias `1024` da chave monotônica 32-bit Ruiz 600-décadas |
| `SCAR_MSL_RUIZ_KEY_MANT_BITS` | `native/src/codec/metal/scar_codec_shaders.metal` | MSL | Largura `21u` de mantissa da chave monotônica 32-bit Ruiz |
| `SCAR_MSL_RUIZ_KEY_F32_SHIFT` | `native/src/codec/metal/scar_codec_shaders.metal` | MSL | Shift `2u` FP32->21b da chave monotônica 32-bit Ruiz |
| `msl_ruiz_equilibrate_from_exp_mant` | `native/src/codec/metal/scar_codec_shaders.metal` | MSL | Equilibrador único Ruiz `2^E + FP16` + deadband `[0.25, 4.0]` em MSL |
| `msl_oblique_is_fast_range` | `native/src/codec/metal/scar_codec_shaders.metal` | MSL | Guarda única de faixa rápida 48-bit DD vs exata `MslDdExp` no projetor oblíquo |
| `msl_oblique_scan_basis_local` | `native/src/codec/metal/scar_codec_shaders.metal` | MSL | Varredura cooperativa de faixa dinâmica `(u_tilde_j, u_j)` do projetor oblíquo |
| `msl_oblique_pass2_elem_fast` | `native/src/codec/metal/scar_codec_shaders.metal` | MSL | Epílogo Pass-2 48-bit DD templated `<CoeffStride>` do projetor oblíquo |
| `msl_oblique_pass2_elem_dd_exp` | `native/src/codec/metal/scar_codec_shaders.metal` | MSL | Epílogo Pass-2 `MslDdExp` templated `<CoeffStride>` do projetor oblíquo |
| `MslObliqueTiledSmem` | `native/src/codec/metal/scar_codec_shaders.metal` | MSL | Arena TG SRAM templated `<MaxR>` (`r16` `7.69 KiB` / `r64` `22.69 KiB`) do projetor oblíquo |
| `msl_oblique_proj_apply_tiled32_impl` | `native/src/codec/metal/scar_codec_shaders.metal` | MSL | Template único 32-frame coalescido do projetor oblíquo em MSL (`r16` e `r64`, `2×`) |
| `msl_fwht64_tg` | `native/src/codec/metal/scar_codec_shaders.metal` | MSL | Transformada `FWHT-64` cooperativa em threadgroup |
| `scar_zarr3_nd_verify_v2_bytes` | `native/include/codec/scar_scientific_codec.h` | C/C++ | Verificador fail-closed Lei 1 de container `SZR6 v2` |
| `scar_bv6_block_scale` | `native/include/codec/scar_scientific_codec.h` | C/C++/CUDA | Leitor alignment-safe de escala por bloco `SC2DSCAR v2` (`FP16_SCALES` ou `FP32`) |
| `scar_bv6_row_exp2` | `native/include/codec/scar_scientific_codec.h` | `C11/C++20` | Oráculo exclusivo de teste em `test_scar_scientific_adversarial.c`/overlay `scar_b2b`, `0` chamadores de produção |
| `scar_arena_init_heap` | `native/include/codec/scar_scientific_codec.h` | C/C++ | Wrapper público científico de inicialização heap de `ScarScratchArena` |
| `scar_arena_destroy` | `native/include/codec/scar_scientific_codec.h` | C/C++ | Wrapper público científico de liberação de `ScarScratchArena` |
| `scar_arena_alloc64` | `native/include/codec/scar_scientific_codec.h` | C/C++ | Wrapper público científico de alocação bump 64B em `ScarScratchArena` |
| `scar_arena_mark` | `native/include/codec/scar_scientific_codec.h` | C/C++ | Checkpoint de topo de `ScarScratchArena` (escopos aninhados 0-malloc) |
| `scar_arena_reset` | `native/include/codec/scar_scientific_codec.h` | C/C++ | Restauração de topo de `ScarScratchArena` para marca anterior |
| `scar_io_load_npy_f32` | `native/include/codec/scar_physics_lab.h` | C/C++ | Carregador fail-closed `.npy` v1.0/v2.0/v3.0 (12 dtypes LE/BE, 1D–4D, `0-ULP` `<f4`) |
| `scar_io_detect_scientific_format_bytes` | `native/include/codec/scar_physics_lab.h` | C/C++ | Detector por prefixo mágico (`FITS`, `NetCDF-3`, `NPY`, `HDF5/CDF5` fail-closed) |
| `scar_io_scientific_format_name` | `native/include/codec/scar_physics_lab.h` | C/C++ | Rótulo canônico legível de `ScarSciFileFormat` |
| `scar_io_load_scientific_array_f32` | `native/include/codec/scar_physics_lab.h` | C/C++ | Carregador científico unificado com auto-detecção mágica e auto-var `NetCDF-3` |
| `scar_sci_eval_metrics_f32` | `native/include/codec/scar_physics_lab.h` | C/C++ | Avaliador único FP64 de RMSE/Rel-RMSE/MaxAbs/SNR, `NaN`/`sNaN` e `zero-bleed` |
| `scar_io_write_comparison_png_ex_f32` | `native/include/codec/scar_physics_lab.h` | C/C++ | Escritor PNG zero-dep RFC 2083/1950/1951 com orientação `flip_y` (`origin='lower'` FITS/CF) |
| `scar_io_write_comparison_png_f32` | `native/include/codec/scar_physics_lab.h` | C/C++ | Wrapper top-down (`flip_y=0`) sobre `scar_io_write_comparison_png_ex_f32` |

### Estado 2 — Uso Único em Header/Shader Compartilhado (`<= 1` consumidor ativo)

| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `SCAR_MSL_ND_HUGE_MAG_BITS` | `native/src/codec/metal/scar_codec_shaders.metal` | `0x47800000u` = `2^+16`, `1×` interno em `msl_nd_range_flags_f32` |
| `SCAR_MSL_ND_TINY_MAG_BITS` | `native/src/codec/metal/scar_codec_shaders.metal` | `0x2B800000u` = `2^-40`, `1×` interno em `msl_nd_range_flags_f32` |
| `SCAR_MSL_ND_FALLBACK_MAG_BITS` | `native/src/codec/metal/scar_codec_shaders.metal` | `0x2B800000u` = `2^-40`, `1×` interno em `msl_nd_needs_dd_exp_fallback` |
| `msl_dd_lt` | `native/src/codec/metal/scar_codec_shaders.metal` | `1×` em `msl_sci2d_quantize_blocks_impl` |
| `msl_dd_fma_f32` | `native/src/codec/metal/scar_codec_shaders.metal` | `1×` em `msl_oblique_pass2_elem_fast` |
| `msl_dd_exp_from_f32` | `native/src/codec/metal/scar_codec_shaders.metal` | `1×` em `msl_oblique_pass2_elem_dd_exp` |
| `msl_median_pair_f32_bits` | `native/src/codec/metal/scar_codec_shaders.metal` | Média FTZ-imune `MslDdExp` de par mediano par em `scar_metal_sci2d_enc_classify_infill_amax_kernel`, `1×` local |
| `scar_cuda_nd_encode_to_buf` | `native/include/codec/scar_scientific_codec.h` | API pública CUDA de encode completo 3D `SCARNDv1`; overlay `scar_b2b` |
| `scar_cuda_gram_sym_f32_async` | `native/include/codec/scar_scientific_codec.h` | API pública CUDA de Gram simétrico `Dekker-WMMA`; overlay `scar_b2b` |
| `scar_cuda_zarr3_nd_decode_contig_async` | `native/include/codec/scar_scientific_codec.h` | API pública CUDA de decode contíguo 14-dtype `SZR6 v2`; overlay `scar_b2b` |
| `scar_zarr3_nd_validate_gpu_decode_args` | `native/include/codec/scar_scientific_codec.h` | Validador Lei 1 de `SZR6 v2`, `1×` interno em `scar_zarr3_nd_prepare_gpu_plan` |
| `msl_sci2d_quant_eval_cand64` | `native/src/codec/metal/scar_codec_shaders.metal` | `1×` em `msl_sci2d_quantize_blocks_impl` |
| `SCAR_MSL_RUIZ_KEY_EXP_MAX` | `native/src/codec/metal/scar_codec_shaders.metal` | `2047`, `1×` em `scar_metal_sci2d_enc_ruiz_pass2_amax_kernel` |
| `SCAR_MSL_RUIZ_KEY_MANT_MASK` | `native/src/codec/metal/scar_codec_shaders.metal` | `0x1FFFFFu`, `1×` em `scar_metal_sci2d_enc_ruiz_pass2_finalize_kernel` |
| `msl_sci2d_frexp_prod_f32` | `native/src/codec/metal/scar_codec_shaders.metal` | Split `frexp` FTZ-imune `(v_lat * bscale) -> (m, e)`, `2×` local em `decode_one_block64` & `enc_rec_bits` |
| `scar_bv6_u8_offset_or` | `native/include/codec/scar_scientific_codec.h` | Helper interno de offset `uint8_t` bounds-checked de `ScarBlockViewV6`, `8×` interno em `scar_scientific_codec.h` |
| `scar_arena_init_ext` | `native/include/codec/scar_scientific_codec.h` | API pública de arena sobre buffer externo 64B via `scar_align64_uptr` |

### Estado 3 — Dívida DRY Aberta

- **0 itens.**
