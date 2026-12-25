# Categoria D2 — Codecs Científicos (`SC2DSCAR v2/v3`, `SCARNDv1`, `SZR6 v2`, Ruiz Bilateral & GPU Encode/Decode/Gather)

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `D2`** · **`100` Estado 1 + `15` Estado 2 = `115` símbolos (`0` Estado 3)**

## Categoria D2 — Codecs Científicos (`SC2DSCAR v2/v3`, `SCARNDv1`, `SZR6 v2`, Ruiz Bilateral & GPU Encode/Decode/Gather)

### Estado 1 — Canônico Compartilhado (Reuso Obrigatório, Zero Bypass)
| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `SCAR_SCI2D_CODEC_D4_VQ4` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Modo canônico `D4 VQ4` em `SC2DSCAR v2/v3` |
| `SCAR_SCI2D_CODEC_GOSSET_E8` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Modo canônico `Gosset E8` em `SC2DSCAR v2/v3` |
| `SCAR_SCI2D_G0_SCALE_SENTINEL` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Sentinela `-1.0f` de bloco Gate G0 puro (`+0.0f` preserva cicatriz ativa) |
| `SCAR_SCI2D_SUBFLAG_RAW_BYPASS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Subflag `0x0001u` de bypass bruto 0-ULP em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Subflag `0x0002u` de equilibração bilateral Ruiz em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_PER_RANK_GAMMA` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Subflag `0x0004u` de ganho per-rank ternário em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_POPCNT_ZMASK` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Subflag `0x0008u` de máscara POPCNT de zeros exatos em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_NEG_ZERO_MASK` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Subflag `0x0010u` de preservação de `-0.0f` em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_ROW_SPIKE_CSR` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Subflag `0x0020u` de patches CSR por linha em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_ADAPTIVE_D4` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Subflag `0x0040u` de codec adaptativo `D4 VQ4` em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_POPCNT_NANMASK` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Subflag `0x0100u` de máscara POPCNT lossless de `NaN`/`sNaN` em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_BLOCK_MEAN_F16` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Subflag `0x0200u` de média DC por bloco `fp16` auto-gatilhada em `SC2DSCAR v2` |
| `SCAR_SCI2D_BLKMEAN_Q8_SCALE` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Escala Q8 (`256u`) do auto-gate invariante a escala de `BLOCK_MEAN_F16` |
| `SCAR_SCI2D_BLKMEAN_Q8_THR_NUM` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Numerador do limiar DC (`3840u`, 15% Q8) do auto-gate `BLOCK_MEAN_F16` |
| `SCAR_SCI2D_BLKMEAN_Q8_THR_DEN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Denominador do limiar DC (`100u`) do auto-gate `BLOCK_MEAN_F16` |
| `scar_core_sci2d_quant_mean_f16_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Quantizador finito IEEE-754 `fp16` FP32 da média DC por bloco (`±SCAR_FP16_MAX_F32`, flush ±0/Inf/NaN -> 0; `Metal MSL` + base de `scar_sci2d_quant_mean_f16`) |
| `scar_core_sci2d_blkmean_q8_gate_passes_u64` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Predicado 64-bit overflow-proof do auto-gate global Q8 `BLOCK_MEAN_F16` (`C99` + `Metal` + `CUDA`) |
| `scar_sci_get_default_d4_lut` | `native/include/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Acessor canônico da LUT `D4 VQ4` 256×4 para codecs científicos GPU/CPU |
| `scar_sci_get_default_d4_soa` | `native/include/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Acessor canônico da LUT `D4 VQ4` transposta `ScarD4LutSoA` 32B-alinhada |
| `scar_sci_get_default_signs64` | `native/include/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Acessor canônico dos 64 sinais científicos `FWHT-64` |
| `scar_sci2d_build_gather_params` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Construtor único de `ScarGpuSci2DGatherParams` (`96B`) para Metal e CUDA |
| `scar_sci2d_validate_block_means_view` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Validador fail-closed de presença, offset canônico 4B-alinhado e bounds de `block_means_f16` (`C99` + `Metal` + `CUDA` + `SCARNDv1`) |
| `scar_sci2d_validate_gather_args` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Validador fail-closed único dos argumentos de gather O(1) `SC2DSCAR v2` (`Metal` + `CUDA`) |
| `scar_sci2d_validate_decode_args` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Validador fail-closed único dos argumentos de decode matricial `SC2DSCAR v2` (`Metal` + `CUDA`) |
| `scar_sci2d_quant_mean_f16` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Quantizador `SCAR_HD` FP64 -> `fp16` finito da média DC por bloco (`C99` + `CUDA` device) |
| `scar_sci2d_blkmean_eval_dc_f64` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Avaliador `SCAR_HD` FP64 de energia DC por bloco (Q8 `[0..256]` + gate `>15%` com guarda `isfinite`; `C99` + `CUDA` device) |
| `scar_sci2d_prep_block64_f32` | `native/include/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Preparação unificada Block-64 (centralização DC com gate per-block `>15%` ou tail-padding `mu_valid`) |
| `scar_sci2d_validate_encode_args` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Validador fail-closed único de encode `SC2DSCAR v2` com `scar_byte_ranges_overlap` e bounds `num_blocks*64*4` (`C99` + `CUDA` + `Metal`) |
| `scar_sci2d_build_enc_prep_params` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Construtor único de `ScarGpuSci2DEncPrepParams` (`32B`) para Metal e CUDA |
| `scar_sci2d_build_enc_rec_params` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Construtor único de `ScarGpuSci2DEncRecParams` (`32B`) para Metal e CUDA |
| `scar_nd_build_gram_params` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Construtor único de `ScarGpuNdGramParams` (`32B`, via `scar_f32_to_bits`) para Metal e CUDA |
| `scar_sci2d_ruiz_equilibrate_elem_f64` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Equilibrador escalar único Ruiz FP64 + deadband `[0.25, 4.0]` (`C99` + `CUDA` Pass 1 & 2) |
| `scar_sci2d_ruiz_choose_col_first_f64` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Decisor único de eixo `col_first` Ruiz (`> 1e35` e `col_spread > row_spread`, `C99` + `CUDA`) |
| `scar_sci2d_pack_padded64_from_2d` | `native/include/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Empacotador único `2D -> [num_blocks * 64]` delegando a `scar_sci2d_prep_block64_f32` (Gate G0, `mu_valid` tail-padding & `BLOCK_MEAN_F16`; `Metal` + `CUDA` `r > 0`) |
| `scar_sci2d_unpack_padded64_to_2d` | `native/include/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Desempacotador único `[num_blocks * 64] -> 2D` + sentinela Gate G0 `-1.0f` (`Metal` + `CUDA` `r > 0`) |
| `ScarSci2DEncBackendOps` | `native/include/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Tabela de hooks de backend GPU para encode unificado `SC2DSCAR v2` (`C99` + `Metal` + `CUDA`) |
| `scar_sci2d_encode_with_backend` | `native/include/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Motor unificado de encode `SC2DSCAR v2` sem duplicação de framing/spikes/CRC32 (`C99` + `Metal` + `CUDA`) |
| `ScarNdEncBackendOps` | `native/include/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Tabela de hooks de backend GPU para encode 3D `SCARNDv1` (`C99` + `Metal` + `CUDA`) |
| `scar_nd_encode_with_backend` | `native/include/scar_codec_internal.h` | C11 / ObjC++ / CUDA | Motor unificado de encode 3D `SCARNDv1` sem duplicação de Gram/Jacobi/framing (`C99` + `Metal` + `CUDA`) |
| `scar_sci2d_validate_quant_blocks_args` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Validador fail-closed único dos argumentos de batch quantize GPU (`Metal` + `CUDA`) |
| `scar_sci2d_build_quant_params` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Construtor único de `ScarGpuSci2DQuantParams` (`32B`) para Metal e CUDA |
| `scar_nd_validate_view_layout` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Validador fail-closed único de layout, bounds e ponteiros canônicos de `ScarNDMmapView` (`O(1)` strip + GPU decode) |
| `scar_nd_validate_decode_args` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Validador fail-closed único de decode GPU 3D `SCARNDv1` delegando a `scar_nd_validate_view_layout` (`Metal` + `CUDA`) |
| `scar_nd_build_synth_params` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Construtor único de `ScarGpuNdSynthParams` (`48B`, incl. `NAN_FIBER` + `POPCNT_NANMASK`) para Metal e CUDA |
| `scar_nd_validate_project_args` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Validador fail-closed único de projeção Tucker 3D `SCARNDv1` (`Metal` + `CUDA`) |
| `ScarZarr3GpuDecodePlan` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Plano único de offsets/tamanhos validados de decode GPU `SZR6 v2` (`Metal` + `CUDA`) |
| `scar_zarr3_nd_prepare_gpu_plan` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Planejador único de offsets `payload/exp2/patches` e `unpack_params` de `SZR6 v2` (`Metal` + `CUDA`) |
| `scar_zarr3_nd_build_unpack_params` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ / CUDA | Construtor único de `ScarGpuSzr6UnpackParams` (`32B`) para Metal e CUDA |
| `scar_metal_sci2d_decode_zerocopy` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ | Decodificador matricial completo `SC2DSCAR v2` Zero-Copy em Apple Metal |
| `scar_metal_sci2d_encode_zerocopy` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ | Codificador matricial completo `SC2DSCAR v2` Zero-Copy em Apple Metal |
| `scar_metal_sci2d_quantize_blocks_zerocopy` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ | Quantizador batch Block-64 `E8`/`D4` Zero-Copy em Apple Metal |
| `scar_metal_nd_decode_zerocopy` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ | Decodificador 3D `SCARNDv1` Zero-Copy (single-command-buffer) em Apple Metal |
| `scar_metal_nd_encode_zerocopy` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ | Codificador 3D `SCARNDv1` Zero-Copy (Gram + Tucker + 2D GPU) em Apple Metal |
| `scar_metal_nd_project_3d_zerocopy` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ | Projeção espectral Tucker 3D `SCARNDv1` Zero-Copy em Apple Metal |
| `scar_metal_zarr3_nd_decode_contig_zerocopy` | `native/include/scar_scientific_codec.h` | C11 / ObjC++ | Decodificador contíguo 14-dtype `SZR6 v2` Zero-Copy (single-command-buffer) em Apple Metal |
| `scar_cuda_sci2d_decode_async` | `native/include/scar_scientific_codec.h` | C11 / C++20 / CUDA | Decodificador matricial `SC2DSCAR v2` assíncrono Zero-Sync em CUDA (`nd_decode` + `nd_encode` + overlay `scar_b2b`) |
| `scar_cuda_sci2d_quantize_blocks_async` | `native/include/scar_scientific_codec.h` | C11 / C++20 / CUDA | Quantizador batch Block-64 `E8`/`D4` assíncrono Zero-Sync em CUDA (`encode_core_async` + `quantize_padded_2d` + overlay `scar_b2b`) |
| `scar_cuda_nd_decode_async` | `native/include/scar_scientific_codec.h` | C11 / C++20 / CUDA | Decodificador 3D `SCARNDv1` assíncrono Zero-Sync em CUDA (`scar_cuda_zarr3_nd_decode_contig_async` + overlay `scar_b2b`) |
| `scar_cuda_nd_project_3d_async` | `native/include/scar_scientific_codec.h` | C11 / C++20 / CUDA | Projeção espectral Tucker 3D `SCARNDv1` assíncrona Zero-Sync em CUDA (`cuda_nd_project_3d_hook` + overlay `scar_b2b`) |
| `scar_cuda_sci2d_encode_to_buf` | `native/include/scar_scientific_codec.h` | C11 / C++20 / CUDA | Codificador matricial completo `SC2DSCAR v2` em GPU CUDA (`cuda_nd_encode_2d_hook` + overlay `scar_b2b`) |
| `ScarCudaSci2DEncCoreOut` | `native/include/scar_scientific_codec.h` | C11 / CUDA | Estrutura de saída device Zero-Sync de `scar_cuda_sci2d_encode_core_async` (`scar_scientific_cuda.cu` + overlay `scar_b2b`) |
| `scar_cuda_sci2d_encode_core_async` | `native/include/scar_scientific_codec.h` | C11 / CUDA | Núcleo device-to-device 100% Zero-Sync `SC2DSCAR v2 r=0` em CUDA (`scar_scientific_cuda.cu` + overlay `scar_b2b`) |
| `SCAR_SCI2D_CODEC_INT4_BLK64` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Modo canônico `2u` `INT4-B64` simétrico `[-7..+7]` em `SC2DSCAR v2` |
| `SCAR_SCI2D_G0_SCALE_F16_SENTINEL` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Sentinela `0xBC00u` (`-1.0f` FP16) de bloco Gate G0 sob `FP16_SCALES` |
| `SCAR_SCI2D_SUBFLAG_FP16_SCALES` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Subflag `0x0400u` de escalas de bloco em `FP16` (`SC2DSCAR v2`, incompatível com `BLOCK_MEAN_F16`) |
| `SCAR_SCI2D_SUBFLAG_E8_MULTISHELL` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Subflag `0x0800u` de cascas radiais 2-bit `E8-MultiShell` em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_INT4_SCAR` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Subflag `0x1000u` de cicatrizes residuais `INT4-B64` (`TA` + `TB` transposto) em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_FWHT_WIDE` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Subflag `0x2000u` de rotação `FWHT-512`/`FWHT-1024` pré-quantização em `SC2DSCAR v2` |
| `SCAR_SCI2D_SUBFLAG_COL_SPIKE_FP16` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Subflag `0x4000u` de correções esparsas por coluna em `FP16` (`ids` estritamente crescentes) |
| `scar_core_sci2d_code_stride` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Stride único de bytes de código por Block-64 (`D4=16`, `E8=8`, `INT4_BLK64=32`) |
| `scar_core_int4_blk64_slab_bytes` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Tamanho co-localizado de slab `INT4-B64` (`align64(blks*32) + blks*2` escalas `FP16`) |
| `ScarSci2DPrecomputedSpec` | `native/include/scar_scientific_codec.h` | C11 / C++20 | Especificação de empacotamento estendido `SC2DSCAR v2` (`E8-MS`/`INT4-B64`/`FWHT-Wide`/`COL_SPIKE`) |
| `scar_fwht_wide_inplace_f32` | `native/include/scar_scientific_codec.h` | C11 / C++20 | Transformada `FWHT-512`/`FWHT-1024` ortogonal com pré-escala `2^E` (`±FLT_MAX`/subnormais) |
| `scar_sci2d_pack_precomputed_to_buf` | `native/include/scar_scientific_codec.h` | C11 / C++20 | Empacotador fail-closed Law-1 de blobs `SC2DSCAR v2` pré-quantizados com auto-validação |
| `scar_core_sci2d_fwht_wide_width` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Resolutor `{512,1024,0}` de largura `FWHT_WIDE` (`scar_scientific_2d.c` encoder+decoder + testes) |
| `scar_core_int4_pack_pair_u8` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Empacotador simétrico `[-7..+7]` em 1 byte (`scar_scientific_2d.c` + testes) |
| `ScarSci2DExtConfig` | `native/include/scar_scientific_codec.h` | C11 / C++20 | Configuração estendida `SC2DSCAR v2` (`E8-MS`/`INT4-B64`/`FWHT-Wide`/`INT4_SCAR`/`COL_SPIKE_FP16`) |
| `scar_sci2d_default_ext_config` | `native/include/scar_scientific_codec.h` | C11 / C++20 | Inicializador canônico de `ScarSci2DExtConfig` (`scar_scientific_2d.c` + `scar-qw4-convert` + testes) |
| `scar_sci2d_encode_extended_to_buf` | `native/include/scar_scientific_codec.h` | C11 / C++20 | Codificador estendido streaming `SC2DSCAR v2` com Ruiz FP64, `FWHT-Wide`, `COL_SPIKE_FP16` e `INT4_SCAR` |
| `scar_quantize_block64_direct_f32` | `native/include/scar_codec_internal.h` | C11 / C++20 | Quantizador raw-domain `E8`/`E8-MS`/`D4` sem `FWHT-64` interno (`apply_fwht64=0`) para tiles pré-rotacionados `FWHT_WIDE` |
| `scar_core_int4_unpack_nibble_i32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Desempacotador de nibble signed 4-bit simétrico `[-7..+7]` (`scar_scientific_2d.c` + `scar_qw4_engine_cpu.c` + `scar_infer_shaders.metal`) |
| `scar_sci2d_build_block_gemv_params` | `native/include/scar_scientific_codec.h` | C11 / C++20 | Construtor fail-closed de `ScarGpuBlockGemvParams` a partir de `ScarBlockViewV6` (C99 + Metal + CUDA) |
| `scar_core_qw4_gemv_num_tiles` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Contagem exata de tiles `FWHT-64/512/1024` de um `ScarGpuBlockGemvParams` (`Metal` + `CUDA` + `scar_qw4_internal.h`, Step 2B) |
| `scar_sci2d_is_legacy_v2_mode` | `native/include/scar_scientific_codec.h` | C11 / C++20 / CUDA | Guarda fail-closed impedindo kernels GPU legados de lerem modos estendidos (`scar_scientific_codec.h` + `scar_scientific_metal.mm` + `scar_scientific_cuda.cu`) |
| `scar_core_align64_u64` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Alinhamento 64B em 64-bit unsigned imune a truncamento 32-bit (`scar_math_2e_core.inc` + `MSL`, Stage B-2) |
| `scar_core_int4_blk64_scales_off` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset relativo 64B-alinhado de escalas FP16 em slab `INT4-B64` (`C99` + `MSL` + `CUDA` + Gate 37, Stage B-2) |
| `scar_core_col_spike_vals_rel_off` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Offset relativo 64B-alinhado de valores FP16 em `COL_SPIKE_FP16` (`C99` + `MSL` + `CUDA` + Gate 37, Stage B-2) |
| `SCAR_SCI2D_IMP_DAMP_MIN_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Piso `0.125` de amortecimento Ruiz ponderado por ativação (`scar_scientific_2d.c` + Gate 39, Wave 2J-4) |
| `SCAR_SCI2D_IMP_DAMP_MAX_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Teto `8.0` de amortecimento Ruiz ponderado por ativação (`scar_scientific_2d.c` + Gate 39, Wave 2J-4) |
| `SCAR_SCI2D_IMP_MAX_POS_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Teto `1.0e12` anti-overflow `log()` em importância de canal (`scar_scientific_2d.c` + `scar-qw4-convert` + Gate 39, Wave 2J-4) |
| `SCAR_SCI2D_IMP_NORM_MIN_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Piso `1.0e-6` de importância normalizada por coluna `s_c / exp(mean_log)` (`scar_scientific_2d.c`, Wave 2J-4) |
| `SCAR_SCI2D_IMP_NORM_MAX_F64` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Teto `1.0e6` de importância normalizada por coluna `s_c / exp(mean_log)` (`scar_scientific_2d.c`, Wave 2J-4) |
| `SCAR_SCI2D_IMP_DEFAULT_ALPHA_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Expoente padrão `0.75f` de importância de canal em `ScarSci2DExtConfig` (`scar_scientific_2d.c` + `scar-qw4-convert` + Gate 39, Wave 2J-4) |
| `SCAR_SCI2D_IMP_ALPHA_MAX_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto `2.0f` fail-closed de `col_imp_alpha` em `ScarSci2DExtConfig` (`scar_scientific_2d.c` + Gate 39, Wave 2J-4) |
| `SCAR_SCI2D_IMP_MIN_POS_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso positivo `1.0e-12f` de canal ativo em Ruiz ponderado (`scar_scientific_2d.c` + `scar-qw4-convert` + Gate 39, Wave 2J-4) |
| `SCAR_D4_CANON_INV_SQRT2_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Fator canônico `1/sqrt(2)` `0.0-ULP` das cascas `D4 VQ4` (`scar_math_2e_core.inc` + Gate 39, Wave 2J-4) |
| `SCAR_D4_CANON_SQRT2_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Fator inverso canônico `sqrt(2)` `0.0-ULP` das cascas `D4 VQ4` (`scar_math_2e_core.inc` + Gate 39, Wave 2J-4) |
| `scar_core_d4_canon_shell_mul_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Multiplicador `0.0-ULP` de casca canônica `D4 VQ4` para LUT `char4` em SRAM (`MSL` + Gate 39, Wave 2J-4) |
| `scar_core_d4_canon_inv_shell_mul_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Multiplicador inverso `0.0-ULP` de quantização inteira `[-5..+5]` da LUT `D4 VQ4` em SRAM (`MSL` + Gate 39, Wave 2J-4) |
| `scar_core_qw4_sgm_row_mw_mul_f32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limitante superior por modo (`8.0`/`3.25`/`2.0`/`2.5` para `INT4_BLK64`/`E8-MS`/`E8`/`D4`) de `|w_lat|` na guarda de Hölder SGM (`MSL` + Gate 39, Wave 2J-4) |

### Estado 2 — Uso Único (`<= 1` uso direto ou `1` TU local, Alvo de Promoção Definido)
| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `scar_cuda_nd_encode_to_buf` | `native/include/scar_scientific_codec.h` | Já em `scar_scientific_codec.h` (API pública CUDA de encode completo 3D `SCARNDv1`; overlay `scar_b2b`, promover no 2º consumidor) |
| `scar_cuda_gram_sym_f32_async` | `native/include/scar_scientific_codec.h` | Já em `scar_scientific_codec.h` (API pública CUDA de Gram simétrico `Dekker-WMMA`; overlay `scar_b2b`, promover no 2º consumidor) |
| `scar_cuda_zarr3_nd_decode_contig_async` | `native/include/scar_scientific_codec.h` | Já em `scar_scientific_codec.h` (API pública CUDA de decode contíguo 14-dtype `SZR6 v2`; overlay `scar_b2b`, promover no 2º consumidor) |
| `scar_zarr3_nd_validate_gpu_decode_args` | `native/include/scar_scientific_codec.h` | Já em `scar_scientific_codec.h` (validador Lei 1 de `SZR6 v2`, `1×` interno em `scar_zarr3_nd_prepare_gpu_plan`; promover no 2º chamador direto) |
| `SCAR_SCI2D_SUBFLAG_BIORTH_DUAL` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (subflag `0x0080u` de `SC2DSCAR v2`; `1×` em `scar_scientific_2d.c`) |
| `SCAR_SCI2D_SUBFLAG_KNOWN_MASK` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (máscara `0x7FFFu` de validação `SC2DSCAR v2`; `scar_scientific_2d.c`) |
| `SCAR_SCI2D_SUBFLAG_LEGACY_MASK` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (máscara `0x03FFu` de subflags legados para guarda fail-closed GPU; `scar_scientific_codec.h`) |
| `scar_core_sci2d_blkmean_eval_dc_f32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (avaliador FP32 de energia DC por bloco + Q8 `[0..256]`; `1×` em `scar_infer_shaders.metal`) |
| `scar_core_int4_byte_sym_valid` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (validador Law-1 de rejeição do nibble `-8`/`0x8`; promover no 2º consumidor direto) |
| `scar_core_int4_blk64_row_code_bytes` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (bytes de códigos `INT4-B64` por linha; promover no 2º consumidor direto) |
| `SCAR_SCI2D_SUBFLAG_GEMV_SUPPORTED_MASK` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (máscara `0x7C86u` de subflags suportados por Block-GEMV, `1×` em `scar_sci2d_build_block_gemv_params`) |
| `scar_v6_read_2d_block_with_tile_o1` | `native/src/c99/scar_scientific_2d.c` | `native/include/scar_codec_internal.h` (leitor Block-64 reutilizando `tile_buf[1024]` pré-transformado `16×` mais rápido em `scar_decode_row_worker`, Wave 2J-4) |
| `scar_ext_eval_phys_err_f64` | `native/src/c99/scar_scientific_2d.c` | `native/include/scar_codec_internal.h` (avaliador de erro físico ponderado por `col_imp_norm` no encoder estendido `SC2DSCAR v2`, `2×` local em `scar_scientific_2d.c`, Wave 2J-4) |
| `scar_sci2d_fwht_wide_width_for_view` | `native/src/c99/scar_scientific_2d.c` | `native/include/scar_codec_internal.h` (resolvedor único de largura `FWHT_WIDE` `{512, 1024, 0}` para `ScarBlockViewV6`, `2×` local em `scar_scientific_2d.c`, Wave 2J-4) |
| `scar_sci2d_decode_fwht_wide_tile_f32` | `native/src/c99/scar_scientific_2d.c` | `native/include/scar_codec_internal.h` (decodificador único de tile `FWHT_WIDE` compartilhado por gather O(1) e `scar_decode_row_worker`, `2×` local em `scar_scientific_2d.c`, Wave 2J-4) |

### Estado 3 — Dívida DRY Aberta
- **0 itens.**
