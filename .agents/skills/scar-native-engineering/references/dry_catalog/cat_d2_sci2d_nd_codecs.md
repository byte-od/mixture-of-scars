# Categoria D2 — `SC2DSCAR v2/v3`, `SCARNDv1`, `SZR6 v2`, `Ruiz` Bilateral & Codecs Científicos

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `D2`** · **`142` Estado 1 + `7` Estado 2 = `149` símbolos (`0` Estado 3)**

## Categoria D2 — `SC2DSCAR v2/v3`, `SCARNDv1`, `SZR6 v2`, `Ruiz` Bilateral & Codecs Científicos

### Estado 1 — Canônico Compartilhado (Reuso Obrigatório, Zero Bypass)
| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `SCAR_SCI2D_CODEC_D4_VQ4` | `native/include/scar_math_2e_core.inc` | All | Modo canônico `D4 VQ4` em `SC2DSCAR v2/v3` |
| `SCAR_SCI2D_CODEC_GOSSET_E8` | `native/include/scar_math_2e_core.inc` | All | Modo canônico `Gosset E8` em `SC2DSCAR v2/v3` |
| `SCAR_SCI2D_G0_SCALE_SENTINEL` | `native/include/scar_math_2e_core.inc` | All | Sentinela `-1.0f` de bloco Gate G0 puro (`+0.0f` preserva cicatriz ativa) |
| `SCAR_SCI2D_SUBFLAG_RAW_BYPASS` | `native/include/scar_math_2e_core.inc` | All | Subflag `0x0001u` de bypass bruto 0-ULP em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ` | `native/include/scar_math_2e_core.inc` | All | Subflag `0x0002u` de equilibração bilateral Ruiz em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_PER_RANK_GAMMA` | `native/include/scar_math_2e_core.inc` | All | Subflag `0x0004u` de ganho per-rank ternário em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_POPCNT_ZMASK` | `native/include/scar_math_2e_core.inc` | All | Subflag `0x0008u` de máscara POPCNT de zeros exatos em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_NEG_ZERO_MASK` | `native/include/scar_math_2e_core.inc` | All | Subflag `0x0010u` de preservação de `-0.0f` em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_ROW_SPIKE_CSR` | `native/include/scar_math_2e_core.inc` | All | Subflag `0x0020u` de patches CSR por linha em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_ADAPTIVE_D4` | `native/include/scar_math_2e_core.inc` | All | Subflag `0x0040u` de codec adaptativo `D4 VQ4` em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_BIORTH_DUAL` | `native/include/scar_math_2e_core.inc` | All | Subflag `0x0080u` de projeção biortogonal dual em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_POPCNT_NANMASK` | `native/include/scar_math_2e_core.inc` | All | Subflag `0x0100u` de máscara POPCNT lossless de `NaN`/`sNaN` em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_BLOCK_MEAN_F16` | `native/include/scar_math_2e_core.inc` | All | Subflag `0x0200u` de média DC por bloco `fp16` auto-gatilhada em `SC2DSCAR v2` |
| `SCAR_SCI2D_BLKMEAN_Q8_SCALE` | `native/include/scar_math_2e_core.inc` | All | Escala Q8 (`256u`) do auto-gate invariante a escala de `BLOCK_MEAN_F16` |
| `SCAR_SCI2D_BLKMEAN_Q8_THR_NUM` | `native/include/scar_math_2e_core.inc` | All | Numerador do limiar DC (`3840u`, 15% Q8) do auto-gate `BLOCK_MEAN_F16` |
| `SCAR_SCI2D_BLKMEAN_Q8_THR_DEN` | `native/include/scar_math_2e_core.inc` | All | Denominador do limiar DC (`100u`) do auto-gate `BLOCK_MEAN_F16` |
| `scar_core_sci2d_quant_mean_f16_f32` | `native/include/scar_math_2e_core.inc` | All | Quantizador finito IEEE-754 `fp16` FP32 da média DC por bloco (`±SCAR_FP16_MAX_F32`, flush ±0/Inf/NaN -> 0) |
| `scar_core_sci2d_blkmean_q8_gate_passes_u64` | `native/include/scar_math_2e_core.inc` | All | Predicado 64-bit overflow-proof do auto-gate global Q8 `BLOCK_MEAN_F16` |
| `scar_sci_get_default_d4_lut` | `native/include/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Acessor canônico da LUT `D4 VQ4` 256×4 para codecs científicos GPU/CPU |
| `scar_sci_get_default_d4_soa` | `native/include/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Acessor canônico da LUT `D4 VQ4` transposta `ScarD4LutSoA` 32B-alinhada |
| `scar_sci_get_default_signs64` | `native/include/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Acessor canônico dos 64 sinais científicos `FWHT-64` |
| `scar_sci2d_build_gather_params` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Construtor único de `ScarGpuSci2DGatherParams` (`96B`) para Metal e CUDA |
| `scar_sci2d_validate_block_means_view` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Validador fail-closed de presença, offset canônico 4B-alinhado e bounds de `block_means_f16` |
| `scar_sci2d_validate_gather_args` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Validador fail-closed único dos argumentos de gather O(1) `SC2DSCAR v2` |
| `scar_sci2d_validate_decode_args` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Validador fail-closed único dos argumentos de decode matricial `SC2DSCAR v2` |
| `scar_sci2d_quant_mean_f16` | `native/include/scar_operator_core.h` | C/C++/CUDA | Quantizador `SCAR_HD` FP64 -> `fp16` finito da média DC por bloco (`C99` + `CUDA` device) |
| `scar_sci2d_blkmean_eval_dc_f64` | `native/include/scar_operator_core.h` | C/C++/CUDA | Avaliador `SCAR_HD` FP64 de energia DC por bloco (Q8 `[0..256]` + gate `>15%` com guarda `isfinite`; `C99` + `CUDA` device) |
| `scar_sci2d_prep_block64_f32` | `native/include/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Preparação unificada Block-64 (centralização DC com gate per-block `>15%` ou tail-padding `mu_valid`) |
| `scar_sci2d_validate_encode_args` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Validador fail-closed único de encode `SC2DSCAR v2` com `scar_byte_ranges_overlap` e bounds `num_blocks*64*4` |
| `scar_sci2d_build_enc_prep_params` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Construtor único de `ScarGpuSci2DEncPrepParams` (`32B`) para Metal e CUDA |
| `scar_sci2d_build_enc_rec_params` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Construtor único de `ScarGpuSci2DEncRecParams` (`32B`) para Metal e CUDA |
| `scar_nd_build_gram_params` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Construtor único de `ScarGpuNdGramParams` (`32B`, via `scar_f32_to_bits`) para Metal e CUDA |
| `scar_sci2d_ruiz_equilibrate_elem_f64` | `native/include/scar_operator_core.h` | C/C++/CUDA | Equilibrador escalar único Ruiz FP64 + deadband `[0.25, 4.0]` (`C99` + `CUDA` Pass 1 & 2) |
| `scar_sci2d_ruiz_choose_col_first_f64` | `native/include/scar_operator_core.h` | C/C++/CUDA | Decisor único de eixo `col_first` Ruiz (`> 1e35` e `col_spread > row_spread`) |
| `scar_sci2d_pack_padded64_from_2d` | `native/include/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Empacotador único `2D -> [num_blocks * 64]` delegando a `scar_sci2d_prep_block64_f32` (Gate G0, `mu_valid` tail-padding & `BLOCK_MEAN_F16`; `Metal` + `CUDA` `r > 0`) |
| `scar_sci2d_unpack_padded64_to_2d` | `native/include/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Desempacotador único `[num_blocks * 64] -> 2D` + sentinela Gate G0 `-1.0f` (`Metal` + `CUDA` `r > 0`) |
| `ScarSci2DEncBackendOps` | `native/include/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Tabela de hooks de backend GPU para encode unificado `SC2DSCAR v2` |
| `scar_sci2d_encode_with_backend` | `native/include/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Motor unificado de encode `SC2DSCAR v2` sem duplicação de framing/spikes/CRC32 |
| `ScarNdEncBackendOps` | `native/include/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Tabela de hooks de backend GPU para encode 3D `SCARNDv1` |
| `scar_nd_encode_with_backend` | `native/include/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Motor unificado de encode 3D `SCARNDv1` sem duplicação de Gram/Jacobi/framing |
| `scar_sci2d_validate_quant_blocks_args` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Validador fail-closed único dos argumentos de batch quantize GPU |
| `scar_sci2d_build_quant_params` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Construtor único de `ScarGpuSci2DQuantParams` (`32B`) para Metal e CUDA |
| `scar_nd_validate_view_layout` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Validador fail-closed único de layout, bounds e ponteiros canônicos de `ScarNDMmapView` (`O(1)` strip + GPU decode) |
| `scar_nd_validate_decode_args` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Validador fail-closed único de decode GPU 3D `SCARNDv1` delegando a `scar_nd_validate_view_layout` |
| `scar_nd_build_synth_params` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Construtor único de `ScarGpuNdSynthParams` (`48B`, incl. `NAN_FIBER` + `POPCNT_NANMASK`) para Metal e CUDA |
| `scar_nd_validate_project_args` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Validador fail-closed único de projeção Tucker 3D `SCARNDv1` |
| `ScarZarr3GpuDecodePlan` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Plano único de offsets/tamanhos validados de decode GPU `SZR6 v2` |
| `scar_zarr3_nd_prepare_gpu_plan` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Planejador único de offsets `payload/exp2/patches` e `unpack_params` de `SZR6 v2` |
| `scar_zarr3_nd_build_unpack_params` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Construtor único de `ScarGpuSzr6UnpackParams` (`32B`) para Metal e CUDA |
| `scar_metal_sci2d_decode_zerocopy` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ | Decodificador matricial completo `SC2DSCAR v2` Zero-Copy em Apple Metal |
| `scar_metal_sci2d_encode_zerocopy` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ | Codificador matricial completo `SC2DSCAR v2` Zero-Copy em Apple Metal |
| `scar_metal_sci2d_quantize_blocks_zerocopy` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ | Quantizador batch Block-64 `E8`/`D4` Zero-Copy em Apple Metal |
| `scar_metal_nd_decode_zerocopy` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ | Decodificador 3D `SCARNDv1` Zero-Copy (single-command-buffer) em Apple Metal |
| `scar_metal_nd_encode_zerocopy` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ | Codificador 3D `SCARNDv1` Zero-Copy (Gram + Tucker + 2D GPU) em Apple Metal |
| `scar_metal_nd_project_3d_zerocopy` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ | Projeção espectral Tucker 3D `SCARNDv1` Zero-Copy em Apple Metal |
| `scar_metal_zarr3_nd_decode_contig_zerocopy` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ | Decodificador contíguo 14-dtype `SZR6 v2` Zero-Copy (single-command-buffer) em Apple Metal |
| `scar_cuda_sci2d_decode_async` | `native/include/scar_scientific_codec.h` | C/C++/CUDA | Decodificador matricial `SC2DSCAR v2` assíncrono Zero-Sync em CUDA (`nd_decode` + `nd_encode` + overlay `scar_b2b`) |
| `scar_cuda_sci2d_quantize_blocks_async` | `native/include/scar_scientific_codec.h` | C/C++/CUDA | Quantizador batch Block-64 `E8`/`D4` assíncrono Zero-Sync em CUDA (`encode_core_async` + `quantize_padded_2d` + overlay `scar_b2b`) |
| `scar_cuda_nd_decode_async` | `native/include/scar_scientific_codec.h` | C/C++/CUDA | Decodificador 3D `SCARNDv1` assíncrono Zero-Sync em CUDA (`scar_cuda_zarr3_nd_decode_contig_async` + overlay `scar_b2b`) |
| `scar_cuda_nd_project_3d_async` | `native/include/scar_scientific_codec.h` | C/C++/CUDA | Projeção espectral Tucker 3D `SCARNDv1` assíncrona Zero-Sync em CUDA (`cuda_nd_project_3d_hook` + overlay `scar_b2b`) |
| `scar_cuda_sci2d_encode_to_buf` | `native/include/scar_scientific_codec.h` | C/C++/CUDA | Codificador matricial completo `SC2DSCAR v2` em GPU CUDA (`cuda_nd_encode_2d_hook` + overlay `scar_b2b`) |
| `ScarCudaSci2DEncCoreOut` | `native/include/scar_scientific_codec.h` | C11 / CUDA | Estrutura de saída device Zero-Sync de `scar_cuda_sci2d_encode_core_async` (`scar_scientific_cuda.cu` + overlay `scar_b2b`) |
| `scar_cuda_sci2d_encode_core_async` | `native/include/scar_scientific_codec.h` | C11 / CUDA | Núcleo device-to-device 100% Zero-Sync `SC2DSCAR v2 r=0` em CUDA (`scar_scientific_cuda.cu` + overlay `scar_b2b`) |
| `SCAR_SCI2D_CODEC_INT4_BLK64` | `native/include/scar_math_2e_core.inc` | All | Modo canônico `2u` `INT4-B64` simétrico `[-7..+7]` em `SC2DSCAR v2` |
| `SCAR_SCI2D_G0_SCALE_F16_SENTINEL` | `native/include/scar_math_2e_core.inc` | All | Sentinela `0xBC00u` (`-1.0f` FP16) de bloco Gate G0 sob `FP16_SCALES` |
| `SCAR_SCI2D_SUBFLAG_FP16_SCALES` | `native/include/scar_math_2e_core.inc` | All | Subflag `0x0400u` de escalas de bloco em `FP16` (`SC2DSCAR v2`, incompatível com `BLOCK_MEAN_F16`) |
| `SCAR_SCI2D_SUBFLAG_E8_MULTISHELL` | `native/include/scar_math_2e_core.inc` | All | Subflag `0x0800u` de cascas radiais 2-bit `E8-MultiShell` em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_INT4_SCAR` | `native/include/scar_math_2e_core.inc` | All | Subflag `0x1000u` de cicatrizes residuais `INT4-B64` (`TA` + `TB` transposto) em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_FWHT_WIDE` | `native/include/scar_math_2e_core.inc` | All | Subflag `0x2000u` de rotação `FWHT-512`/`FWHT-1024` pré-quantização em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_COL_SPIKE_FP16` | `native/include/scar_math_2e_core.inc` | All | Subflag `0x4000u` de correções esparsas por coluna em `FP16` (`ids` estritamente crescentes) |
| `SCAR_SCI2D_SUBFLAG_SCALE_TILE512` | `native/include/scar_math_2e_core.inc` | All | Subflag `0x8000u` de 1 escala `FP16` compartilhada por tile 512-col (`8` Block-64 -> `blk >> 3`, exige `FP16_SCALES` e `cols%512==0`) |
| `scar_core_sci2d_scale_idx` | `native/include/scar_math_2e_core.inc` | All | Mapeador canônico de índice de escala por Block-64 (`blk >> 3` sob `SCALE_TILE512`, senão `blk`) |
| `scar_core_sci2d_num_scales_u64` | `native/include/scar_math_2e_core.inc` | All | Contagem canônica 64-bit de escalas de bloco (`num_blocks >> 3` sob `SCALE_TILE512`, senão `num_blocks`) |
| `scar_core_sci2d_code_stride` | `native/include/scar_math_2e_core.inc` | All | Stride único de bytes de código por Block-64 (`D4=16`, `E8=8`, `INT4=32`, `DUAL/RACE4/JOINT4=16`, `TRIPLE=24`, `E8H/HOLO4/E8H10=12`) |
| `scar_core_int4_blk64_slab_bytes` | `native/include/scar_math_2e_core.inc` | All | Tamanho co-localizado de slab `INT4-B64` (`align64(blks*32) + blks*2` escalas `FP16`) |
| `ScarSci2DPrecomputedSpec` | `native/include/scar_scientific_codec.h` | C/C++ | Especificação de empacotamento estendido `SC2DSCAR v2` (`E8-MS`/`INT4-B64`/`FWHT-Wide`/`COL_SPIKE`) |
| `scar_fwht_wide_inplace_f32` | `native/include/scar_scientific_codec.h` | C/C++ | Transformada `FWHT-512`/`FWHT-1024` ortogonal com pré-escala `2^E` (`±FLT_MAX`/subnormais) |
| `scar_sci2d_pack_precomputed_to_buf` | `native/include/scar_scientific_codec.h` | C/C++ | Empacotador fail-closed Law-1 de blobs `SC2DSCAR v2` pré-quantizados com auto-validação |
| `scar_core_sci2d_fwht_wide_width` | `native/include/scar_math_2e_core.inc` | All | Resolutor `{512,1024,0}` de largura `FWHT_WIDE` |
| `scar_core_int4_pack_pair_u8` | `native/include/scar_math_2e_core.inc` | All | Empacotador simétrico `[-7..+7]` em 1 byte |
| `ScarSci2DExtConfig` | `native/include/scar_scientific_codec.h` | C/C++ | Configuração estendida `SC2DSCAR v2` (`E8-MS`/`INT4-B64`/`FWHT-Wide`/`INT4_SCAR`/`COL_SPIKE_FP16`) |
| `scar_sci2d_default_ext_config` | `native/include/scar_scientific_codec.h` | C/C++ | Inicializador canônico de `ScarSci2DExtConfig` |
| `scar_sci2d_encode_extended_to_buf` | `native/include/scar_scientific_codec.h` | C/C++ | Codificador estendido streaming `SC2DSCAR v2` com Ruiz FP64, `FWHT-Wide`, `COL_SPIKE_FP16` e `INT4_SCAR` |
| `scar_quantize_block64_direct_f32` | `native/include/scar_codec_internal.h` | C/C++ | Quantizador raw-domain `E8`/`E8-MS`/`D4` sem `FWHT-64` interno (`apply_fwht64=0`) para tiles pré-rotacionados `FWHT_WIDE` |
| `scar_core_int4_unpack_nibble_i32` | `native/include/scar_math_2e_core.inc` | All | Desempacotador de nibble signed 4-bit simétrico `[-7..+7]` |
| `scar_sci2d_build_block_gemv_params` | `native/include/scar_scientific_codec.h` | C/C++ | Construtor fail-closed de `ScarGpuBlockGemvParams` a partir de `ScarBlockViewV6` |
| `scar_core_qw4_gemv_num_tiles` | `native/include/scar_math_2e_core.inc` | All | Contagem exata de tiles `FWHT-64/512/1024` de um `ScarGpuBlockGemvParams` |
| `scar_sci2d_is_legacy_v2_mode` | `native/include/scar_scientific_codec.h` | C/C++/CUDA | Guarda fail-closed impedindo kernels GPU legados de lerem modos estendidos |
| `scar_core_align64_u64` | `native/include/scar_math_2e_core.inc` | All | Alinhamento 64B em 64-bit unsigned imune a truncamento 32-bit |
| `scar_core_int4_blk64_scales_off` | `native/include/scar_math_2e_core.inc` | All | Offset relativo 64B-alinhado de escalas FP16 em slab `INT4-B64` |
| `scar_core_col_spike_vals_rel_off` | `native/include/scar_math_2e_core.inc` | All | Offset relativo 64B-alinhado de valores FP16 em `COL_SPIKE_FP16` |
| `SCAR_SCI2D_IMP_DAMP_MIN_F64` | `native/include/scar_math_2e.h` | C/C++/CUDA | Piso `0.125` de amortecimento Ruiz ponderado por ativação |
| `SCAR_SCI2D_IMP_DAMP_MAX_F64` | `native/include/scar_math_2e.h` | C/C++/CUDA | Teto `8.0` de amortecimento Ruiz ponderado por ativação |
| `SCAR_SCI2D_IMP_MAX_POS_F64` | `native/include/scar_math_2e.h` | C/C++/CUDA | Teto `1.0e12` anti-overflow `log()` em importância de canal |
| `SCAR_SCI2D_IMP_NORM_MIN_F64` | `native/include/scar_math_2e.h` | C/C++/CUDA | Piso `1.0e-6` de importância normalizada por coluna `s_c / exp(mean_log)` |
| `SCAR_SCI2D_IMP_NORM_MAX_F64` | `native/include/scar_math_2e.h` | C/C++/CUDA | Teto `1.0e6` de importância normalizada por coluna `s_c / exp(mean_log)` |
| `SCAR_SCI2D_IMP_DEFAULT_ALPHA_F32` | `native/include/scar_math_2e_core.inc` | All | Expoente padrão `0.75f` de importância de canal em `ScarSci2DExtConfig` |
| `SCAR_SCI2D_IMP_ALPHA_MAX_F32` | `native/include/scar_math_2e_core.inc` | All | Teto `2.0f` fail-closed de `col_imp_alpha` em `ScarSci2DExtConfig` |
| `SCAR_SCI2D_IMP_MIN_POS_F32` | `native/include/scar_math_2e_core.inc` | All | Piso positivo `1.0e-12f` de canal ativo em Ruiz ponderado |
| `SCAR_D4_CANON_INV_SQRT2_F32` | `native/include/scar_math_2e_core.inc` | All | Fator canônico `1/sqrt(2)` `0.0-ULP` das cascas `D4 VQ4` |
| `SCAR_D4_CANON_SQRT2_F32` | `native/include/scar_math_2e_core.inc` | All | Fator inverso canônico `sqrt(2)` `0.0-ULP` das cascas `D4 VQ4` |
| `scar_core_d4_canon_shell_mul_f32` | `native/include/scar_math_2e_core.inc` | All | Multiplicador `0.0-ULP` de casca canônica `D4 VQ4` para LUT `char4` em SRAM |
| `scar_core_d4_canon_inv_shell_mul_f32` | `native/include/scar_math_2e_core.inc` | All | Multiplicador inverso `0.0-ULP` de quantização inteira `[-5..+5]` da LUT `D4 VQ4` em SRAM |
| `scar_core_qw4_sgm_row_mw_mul_f32` | `native/include/scar_math_2e_core.inc` | All | Limitante superior exato por modo (`0..9`) de `\|w_lat\|` na guarda de Hölder SGM (`8.0`/`3.25`/`2.0`/`2.5`/`3.625`/`4.5`/`4.0`/`3.5`) |
| `SCAR_SCI2D_CODEC_TWISTED_DUAL_E8` | `native/include/scar_math_2e_core.inc` | All | Modo canônico `3u` `Twisted Dual-E8` (`16 B/blk64` códigos + escala `FP16`, `2.25 bpw`) |
| `SCAR_SCI2D_CODEC_RACE4_TWISTED_E8` | `native/include/scar_math_2e_core.inc` | All | Modo canônico `4u` `Race-4×Rot Twisted-E8` (`16 B` códigos + `2 B` `rot_sel_u16` + escala `FP16`, `2.50 bpw`) |
| `SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8` | `native/include/scar_math_2e_core.inc` | All | Modo canônico `5u` `Twisted Triple-E8` (`24 B/blk64` códigos + escala `FP16`, `3.25 bpw`) |
| `SCAR_SCI2D_CODEC_JOINT_RACE4_E8` | `native/include/scar_math_2e_core.inc` | All | Modo canônico `6u` `Joint-Race4 Twisted-E8` (`16 B` códigos + `2 B` `rot_sel_u16`, pares co-rotacionados `(I,Q0)..(Q2,Q3)` em `4` planos) |
| `SCAR_SCI2D_CODEC_E8H_12B` | `native/include/scar_math_2e_core.inc` | All | Modo canônico `7u` `Construction-A E8H-12b` (`12 B/blk64` split-planar `[oi[8],h4_pack[4]]`, `1.531 bpw` c/ `SCALE_TILE512`) |
| `SCAR_SCI2D_CODEC_HOLO4_E8H_14B` | `native/include/scar_math_2e_core.inc` | All | Modo canônico `8u` `Holo4-E8H-14b` (`12 B/blk64` + `2 B` `rot_sel_u16`, `4` orientações `{I,Q0..Q2}`, `1.781 bpw` c/ `SCALE_TILE512`) |
| `SCAR_SCI2D_CODEC_E8H_14B_PURE` | `native/include/scar_math_2e_core.inc` | All | Modo canônico `9u` `E8H-14b-Pure` (`12 B` + `2 B` `oi_hi2_u16`, `1.019` órbitas $S_8$-isotrópicas `n2<=64`, `FWHT_WIDE` obrigatório, `1.781 bpw` c/ `SCALE_TILE512`) |
| `SCAR_E8H10_MAX_ORBIT` | `native/include/scar_math_2e_core.inc` | All | Índice máximo válido `1019u` da tabela `E8H-10b` (`0` vácuo, `1..1019` ativos, `1020..1023` proibidos) |
| `SCAR_E8H10_LUT_LEN` | `native/include/scar_math_2e_core.inc` | All | Comprimento `1024u` (`2.048 B`) da tabela canônica `uint16_t` `E8H-10b` (0 B extras em `Qw4LatLutSmem`) |
| `SCAR_TWISTED_E8_RHO1_F32` | `native/include/scar_math_2e_core.inc` | All | Fator diádico exato `0.5625f` (`9/16`) do plano residual `Leaf-2` `Twisted-E8` |
| `SCAR_TWISTED_E8_RHO2_F32` | `native/include/scar_math_2e_core.inc` | All | Fator diádico exato `0.3125f` (`5/16`) do plano residual `Leaf-3` `Twisted-E8` |
| `SCAR_TWISTED_E8_NUM_ORIENTS` | `native/include/scar_math_2e_core.inc` | All | Contagem canônica `4u` de orientações discretas `m ∈ {0..3}` (`RACE4`/`JOINT_RACE4`/`HOLO4_E8H`) |
| `SCAR_TWISTED_E8_MAX_EXTRA_PLANES` | `native/include/scar_math_2e_core.inc` | All | Teto canônico `4u` de planos extras não-escalados `Q_pl^T x` (`scar_core_sci2d_twisted_extra_planes` + `SCAR_TWISTED_E8_XROT_TOTAL_PLANES`) |
| `SCAR_TWISTED_E8_XROT_TOTAL_PLANES` | `native/include/scar_math_2e_core.inc` | All | Total canônico `5u` (`1 + 4`) de planos `x_rot` (base `FWHT` + até `4` planos não-escalados `Q_pl^T x`) |
| `SCAR_SCI2D_SUBFLAG_GEMV_SUPPORTED_MASK` | `native/include/scar_math_2e_core.inc` | All | Máscara `0xFC86u` de subflags suportados por Block-GEMV (validada em `scar_sci2d_build_block_gemv_params` e `scar_scientific_2d.c`) |
| `scar_core_sci2d_is_twisted_e8` | `native/include/scar_math_2e_core.inc` | All | Predicado único de pertencimento à família composta `Twisted-E8` (`codec_mode ∈ {3, 4, 5, 6}`, códigos `<= 240`) |
| `scar_core_sci2d_is_e8h` | `native/include/scar_math_2e_core.inc` | All | Predicado único de pertencimento à família `Construction-A E8H` 8-bit (`codec_mode ∈ {7, 8}`, `12 B/blk64`) |
| `scar_core_sci2d_is_e8h10` | `native/include/scar_math_2e_core.inc` | All | Predicado único de pertencimento à família `Construction-A E8H` 10-bit $S_8$-isotrópica (`codec_mode == 9u`, `FWHT_WIDE` obrigatório) |
| `scar_core_sci2d_has_rot_sel_u16` | `native/include/scar_math_2e_core.inc` | All | Predicado único do sidecar `rot_sel_u16` (`codec_mode ∈ {4, 6, 8}`) |
| `scar_core_sci2d_twisted_rot_active` | `native/include/scar_math_2e_core.inc` | All | Predicado único de ativação do seletor de rotação Twisted (`RACE4: c2!=0`, `JOINT_RACE4: (c1\|c2)!=0`) |
| `scar_core_sci2d_has_aux_u16` | `native/include/scar_math_2e_core.inc` | All | Predicado único de presença do plano auxiliar `uint16` por bloco (`E8-MS` `shells_u16`, `RACE4`/`JOINT_RACE4`/`HOLO4_E8H` `rot_sel_u16` ou `E8H_14B_PURE` `oi_hi2_u16`) |
| `scar_core_sci2d_twisted_extra_planes` | `native/include/scar_math_2e_core.inc` | All | Contagem de planos ortogonais não-escalados `Q_pl^T x` (`Dual=1`, `Triple=2`, `Holo4=3`, `Race4/Joint4=4`, `E8H_12B/E8H_14B_PURE=0`) |
| `scar_core_twisted_e8_apply_stage_f32` | `native/include/scar_math_2e_core.inc` | All | Estágio ortogonal `Uniform3+SignMask` 2×2 por índice de estágio (`0..2`, mantém apenas 3 escalares vivos por estágio, `-6` GPRs de pico) |
| `scar_core_twisted_e8_butterfly_inplace_f32` | `native/include/scar_math_2e_core.inc` | All | Borboleta ortogonal enxuta in-place de 3 estágios $Q_m$/$Q_m^\top$ para octetos finitos limitados (`E8` / `s_tile` / encoder / C99 / Metal / CUDA) |
| `scar_core_twisted_e8_add_plane_f32` | `native/include/scar_math_2e_core.inc` | All | Acumulador único in-place de plano residual `Twisted-E8` (`io_w8 += rho * Q_m io_u`, `-8` GPRs) em C99, Metal MSL e CUDA |
| `scar_core_e8h_unpack_h4` | `native/include/scar_math_2e_core.inc` | All | Extrator canônico do nibble Hamming `[8,4,4]` (`h4`) de `h4_pack[g>>1]` por paridade de `octad_idx` |
| `scar_core_e8h_hamming84_mask` | `native/include/scar_math_2e_core.inc` | All | Gerador branchless 4-XOR de palavras-código `RM(1,3)` Extended Hamming `[8,4,4]` (`0` tabelas) |
| `scar_core_e8h_digit_to_signed_i32` | `native/include/scar_math_2e_core.inc` | All | Mapeador canônico de dígito 2-bit `E8H` para coordenada `2*E8` (`0→+1, 1→-3, 2→+5, 3→0` vácuo) |
| `scar_core_e8h_orbit_pack_u16` | `native/include/scar_math_2e_core.inc` | All | Switch stateless das 255 órbitas ímpares mínimas `n2<=48` + `0xFFFFu` vácuo (`0` `#ifdef`, `0` `.local`, `0` `-Wunused-const-variable`) |
| `scar_core_e8h_decode_octad_f32` | `native/include/scar_math_2e_core.inc` | All | Decodificador canônico `Construction-A E8H` em escala `0.5f` (`RMS ~ 1.0`) com rotação externa opcional `P_m` (`0=I, 1..3=Q_{0..2}`) |
| `scar_get_canonical_e8h_orbits_u16` | `native/include/scar_codec_internal.h` | `C11/C++20` | Exportador da tabela canônica de 256 órbitas `E8H` (`libscar_codec` + ponte Python `scar_codec_bridge.py`) |
| `scar_core_e8h10_digit_to_signed_i32` | `native/include/scar_math_2e_core.inc` | All | Mapeador canônico de dígito 2-bit `E8H-10b` para coordenada `2*E8` (`0→+1, 1→-3, 2→+5, 3→-7`, vácuo `0xFFFFu` separado) |
| `scar_core_e8h_shell_edge_u32` | `native/include/scar_math_2e_core.inc` | All | Fronteiras canônicas das 8 cascas `Construction-A E8H / E8H-10b` (`1,2,10,38,102,228,452,796,1020`; fonte única para `scar_codec_simd.c`, `scar_scientific_2d.c` e testes) |
| `scar_core_e8h10_unpack_oi` | `native/include/scar_math_2e_core.inc` | All | Desempacotador único 10-bit `oi = lo8 \| (hi2 << 8)` para `SCAR_SCI2D_CODEC_E8H_14B_PURE` |
| `scar_core_e8h10_decode_pack_octad_f32` | `native/include/scar_math_2e_core.inc` | All | Decodificador canônico `E8H / E8H-10b` a partir de `pk` `uint16` em escala `0.5f` (fail-closed `0xFFFFu → 0`) |
| `scar_get_canonical_e8h10_orbits_u16` | `native/include/scar_codec_internal.h` | `C11/C++20` | Exportador da tabela canônica de `1.024` entradas `E8H-10b` (`1.019` órbitas $S_8$-isotrópicas, CRC32 `0x9EE80AEFu`) |
| `scar_e8h_rm13_fwht8_f64` | `native/include/scar_codec_internal.h` | `C11/C++20` | Borboleta bit-exata `FWHT-8 RM(1,3)` de 24 ops (`PERM={7,4,5,2,6,1,0,3}`, fonte única para `scar_scientific_2d.c` e `Gate 51`) |
| `scar_core_int4_byte_sym_valid` | `native/include/scar_math_2e_core.inc` | `C11/C++20/CUDA/MSL` | Validador Law-1 de rejeição do nibble `-8`/`0x8` |

### Estado 2 — Uso Único (`<= 1` uso direto ou `1` TU local, Alvo de Promoção Definido)
| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `scar_cuda_nd_encode_to_buf` | `native/include/scar_scientific_codec.h` | API pública CUDA de encode completo 3D `SCARNDv1`; overlay `scar_b2b` |
| `scar_cuda_gram_sym_f32_async` | `native/include/scar_scientific_codec.h` | API pública CUDA de Gram simétrico `Dekker-WMMA`; overlay `scar_b2b` |
| `scar_cuda_zarr3_nd_decode_contig_async` | `native/include/scar_scientific_codec.h` | API pública CUDA de decode contíguo 14-dtype `SZR6 v2`; overlay `scar_b2b` |
| `scar_zarr3_nd_validate_gpu_decode_args` | `native/include/scar_scientific_codec.h` | Validador Lei 1 de `SZR6 v2`, `1×` interno em `scar_zarr3_nd_prepare_gpu_plan` |
| `SCAR_SCI2D_SUBFLAG_KNOWN_MASK` | `native/include/scar_math_2e_core.inc` | Máscara `0xFFFFu` de validação `SC2DSCAR v2`; `scar_scientific_2d.c` |
| `SCAR_SCI2D_SUBFLAG_LEGACY_MASK` | `native/include/scar_math_2e_core.inc` | Máscara `0x03FFu` de subflags legados para guarda fail-closed GPU; `scar_scientific_codec.h` |
| `scar_core_sci2d_blkmean_eval_dc_f32` | `native/include/scar_math_2e_core.inc` | Avaliador FP32 de energia DC por bloco + Q8 `[0..256]`; `1×` em `scar_infer_shaders.metal` |

### Estado 3 — Dívida DRY Aberta
- **0 itens.**
