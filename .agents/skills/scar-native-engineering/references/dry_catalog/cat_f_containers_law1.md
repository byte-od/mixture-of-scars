# Categoria F — Containers `mmap`, Validadores Lei 1, `.sfield.scar v9`, `.uscar v2`, `.stel`, `.scarshard` & `SZR6`

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `F`** · **`201` Estado 1 + `32` Estado 2 = `233` símbolos (`0` Estado 3)**

## Categoria F — Containers `mmap`, Validadores Lei 1, `.sfield.scar v9`, `.uscar v2`, `.stel`, `.scarshard` & `SZR6`

### Estado 1 — Canônico Compartilhado (Reuso Obrigatório, Zero Bypass)
| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `scar_crc32_compute` | `native/include/scar_containers.h` | C11 / C++20 / CUDA | CRC32 IEEE 802.3 canônico de todos os containers |
| `scar_crc32_shift_zeros` | `native/include/scar_math_2e.h` | C11 / C++20 | Deslocamento $\text{GF}(2)$ de CRC32 sobre zeros à direita |
| `scar_crc32_delta_region` | `native/include/scar_math_2e.h` | C11 / C++20 | Atualização incremental $\text{GF}(2)$ de CRC32 (`< 1 ms` GDPR wipe) |
| `scar_spans64_verify_disjoint` | `native/include/scar_math_2e.h` | C11 / C++20 | Validador global Lei 1 de intervalos disjuntos 64-bit |
| `scar_pack_golden_exec_caps` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Empacotador de capacidades `f2_max_patch_bytes`/`wy_chunk_size` em v9 |
| `scar_unpack_golden_exec_caps` | `native/include/scar_math_2e.h` | C11 / C++20 / CUDA | Desempacotador de capacidades de execução em `GOLDEN_U_LANG` v9 |
| `SCAR_SFIELD_BUS_CAPS_TAG` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Bit 31 `0x80000000u` marcador de capacidades `ring_len`/`biorth_slots` em `HEAD_SCALARS` v9 |
| `SCAR_SFIELD_MAX_RING_LEN` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Limite canônico `0x7FFFu` (`32767u`) de `ring_len` em `.sfield.scar v9` e CLI |
| `SCAR_SFIELD_MAX_BIORTH_SLOTS` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Limite canônico `0xFFFFu` (`65535u`) de `biorth_slots` em `.sfield.scar v9` e CLI |
| `SCAR_BIORTH_MAX_BUCKETS` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Limite canônico `64u` de `biorth_buckets` em `.sfield.scar v9` e CLI |
| `SCAR_SFIELD_DEFAULT_RING_LEN` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Padrão canônico `16u` de `ring_len` Titan em `.sfield.scar v9` |
| `SCAR_SFIELD_DEFAULT_BIORTH_SLOTS` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Padrão canônico `16u` de `biorth_slots` Titan em `.sfield.scar v9` |
| `SCAR_SFIELD_DEFAULT_BIORTH_BUCKETS` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Padrão canônico `4u` de `biorth_buckets` Titan em `.sfield.scar v9` |
| `scar_pack_sfield_bus_caps` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Empacotador de capacidades `ring_len`/`biorth_slots` em `HEAD_SCALARS` v9 |
| `scar_unpack_sfield_bus_caps` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Desempacotador de capacidades `ring_len`/`biorth_slots` em `HEAD_SCALARS` v9 |
| `scar_validate_biorth_buckets` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Validador único fail-closed de geometria `(biorth_slots, biorth_buckets)` em `scar_model_layout.h` |
| `scar_validate_sfield_bus_caps` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Validador/canonicalizador único fail-closed de `(ring_len, biorth_slots, biorth_buckets)` v9 (`scar_operator_core.c` + `scar_container.c` + `uvv_titan_engine.cu` + `scar_train_main.cu`) |
| `scar_pack_sfield_biorth_buckets` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Empacotador de `biorth_buckets` (`SCAR_SFIELD_BUS_CAPS_TAG \| bb`) em `SCAR_LID_OUT_BUS_ANCHORS.rank` v9 (`scar_container.c` + `uvv_titan_engine.cu`) |
| `scar_unpack_sfield_biorth_buckets` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Desempacotador e validador fail-closed Lei 1 de `biorth_buckets` em `SCAR_LID_OUT_BUS_ANCHORS.rank` v9 (`scar_model_layout.h` + `test_c99_phase0.c`) |
| `scar_unpack_sfield_scache_caps` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Desempacotador/validador único fail-closed de `(ring_len, biorth_slots, biorth_buckets)` v9 (`scar_operator_core.c` + `scar_container.c` ×2) |
| `scar_sfield_v9_is_primary_e8_lid` | `native/include/scar_model_layout.h` | C11 / C++20 / CUDA | Predicado de camada `E8` primária obrigatória com `rank >= 1` |
| `SCAR_V6_2D_V3_ROW_DEQ_IDX` | `native/include/scar_containers.h` | C11 / C++20 | Índice `0u` de metadado `row_deq` no cabeçalho `.scar v6` 2D v3 |
| `SCAR_V6_2D_V3_GAMMA_OFF_IDX` | `native/include/scar_containers.h` | C11 / C++20 | Índice `1u` de offset `gamma` per-rank no cabeçalho `.scar v6` 2D v3 |
| `SCAR_V6_2D_V3_PADDED_COLS_IDX` | `native/include/scar_containers.h` | C11 / C++20 | Índice `2u` de `padded_cols` no cabeçalho `.scar v6` 2D v3 |
| `SCAR_ND_MAX_DIMS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Posto dimensional máximo `32u` de containers `SCARNDv1` / `SZR6 v2` |
| `SCAR_ND_MAX_D0` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Limite espectral `2048u` do eixo `d0` de `SCARNDv1` |
| `SCAR_ND_FLAG_ZERO_FIBER` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Flag `0x01u` de máscara de fibras nulas `SCARNDv1` |
| `SCAR_ND_FLAG_NAN_FIBER` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Flag `0x02u` de máscara de fibras 100% `NaN` `SCARNDv1` |
| `SCAR_ND_FLAG_HAS_SPIKES3D` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Flag `0x04u` de spikes 3D bit-exatos `SCARNDv1` |
| `SCAR_ND_FLAG_RAW_BYPASS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Flag `0x08u` de bypass bruto 0-ULP `SCARNDv1` |
| `SCAR_ND_FLAG_POPCNT_NANMASK` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Flag `0x10u` de máscara POPCNT voxel-wise de `NaN` parcial em `t` (`SCARNDv1`) |
| `SCAR_ND_FLAG_KNOWN_MASK` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Máscara `0x1Fu` de flags válidas `SCARNDv1` |
| `scar_popcnt_section_bytes_u64` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Cálculo overflow-safe de tamanho de seção POPCNT (`8 + dir*8 + active*8 + dir*4`) |
| `scar_popcnt_validate_header_bounds` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Validação fail-closed Law-1 de cabeçalho e bounds de seção POPCNT |
| `scar_popcnt_prefix_lookup` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Lookup O(1) alignment-safe de bitmask POPCNT (`SC2DSCAR v2` + `SCARNDv1`) |
| `scar_popcnt_reserve_section` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Reserva 64B-alinhada de seção POPCNT (`SC2DSCAR v2` + `SCARNDv1`) |
| `scar_popcnt_write_section` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Escritor alignment-safe de seção POPCNT (`SC2DSCAR v2` + `SCARNDv1`) |
| `scar_popcnt_validate_section` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Validador Law-1 de cabeçalho/bounds + registro de `ScarSpan64` de seção POPCNT (`SC2DSCAR v2` + `SCARNDv1`) |
| `scar_popcnt_validate_dir_strict` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Validador estrito de diretório POPCNT (trailing bits + prefixos monotônicos + total `active_cnt`) |
| `SCAR_ZARR_DT_BOOL` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Código canônico `0u` de `BOOL` em `SZR6 v2` (`ScarZarrDtype` delega) |
| `SCAR_ZARR_DT_I8` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Código canônico `1u` de `I8` em `SZR6 v2` |
| `SCAR_ZARR_DT_I16` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Código canônico `2u` de `I16` em `SZR6 v2` |
| `SCAR_ZARR_DT_I32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Código canônico `3u` de `I32` em `SZR6 v2` |
| `SCAR_ZARR_DT_I64` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Código canônico `4u` de `I64` em `SZR6 v2` |
| `SCAR_ZARR_DT_U8` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Código canônico `5u` de `U8` em `SZR6 v2` |
| `SCAR_ZARR_DT_U16` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Código canônico `6u` de `U16` em `SZR6 v2` |
| `SCAR_ZARR_DT_U32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Código canônico `7u` de `U32` em `SZR6 v2` |
| `SCAR_ZARR_DT_U64` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Código canônico `8u` de `U64` em `SZR6 v2` |
| `SCAR_ZARR_DT_F16` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Código canônico `9u` de `F16` em `SZR6 v2` |
| `SCAR_ZARR_DT_F32` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Código canônico `10u` de `F32` em `SZR6 v2` |
| `SCAR_ZARR_DT_F64` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Código canônico `11u` de `F64` em `SZR6 v2` |
| `SCAR_ZARR_DT_C64` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Código canônico `12u` de `C64` em `SZR6 v2` |
| `SCAR_ZARR_DT_C128` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Código canônico `13u` de `C128` em `SZR6 v2` |
| `SCAR_ZND_FLAG_RAW_CHUNK` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Flag `0x0001u` de chunk bruto 0-ULP em `SZR6 v2` (`ScarZarr3NdHeaderV2.zflags`) |
| `SCAR_ZND_FLAG_AUTH_V64` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Flag `0x0002u` de autenticação 64-bit em `SZR6 v2` (`ScarZarr3NdHeaderV2.zflags`) |
| `SCAR_ZND_FLAG_BIG_ENDIAN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Flag `0x0004u` de ordenação big-endian em `SZR6 v2` (`ScarZarr3NdHeaderV2.zflags`) |
| `SCAR_ZND_FLAG_ND_TUCKER` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Flag `0x0008u` de decomposição Tucker N-D em `SZR6 v2` (`ScarZarr3NdHeaderV2.zflags`) |
| `SCAR_ZND_FLAG_F64_EXP2E` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Flag `0x0010u` de expoente FP64 `2^E` em `SZR6 v2` (`ScarZarr3NdHeaderV2.zflags`) |
| `SCAR_ZND_FLAG_F64_PATCH` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Flag `0x0020u` de patches FP64 exatos em `SZR6 v2` (`ScarZarr3NdHeaderV2.zflags`) |
| `SCAR_ZND_FLAG_EXACT_ELEM_U64` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Flag `0x0040u` de transporte lossless `uint64_t` bit-exato em `SZR6 v2` (`ScarZarr3NdHeaderV2.zflags`) |
| `scar_mmap_open` | `native/include/scar_containers.h` | C11 / C++20 / CUDA | Abertura `mmap` segura (regular file only, sem symlink-race) |
| `scar_mmap_close` | `native/include/scar_containers.h` | C11 / C++20 / CUDA | Fechamento seguro `munmap` + `close` de `ScarMmapView` |
| `scar_v6_max_encoded_bytes` | `native/include/scar_codec_internal.h` | C11 / C++20 | Capacidade máxima determinística de container `.scar v6` 1D |
| `scar_v6_encode_f32_to_buf` | `native/include/scar_codec_internal.h` | C11 / C++20 | Codificador canônico `.scar v6` 1D em buffer |
| `scar_v6_max_encoded_2d_bytes` | `native/include/scar_api.h` | C11 / C++20 | Capacidade máxima determinística de container `.scar v6` 2D (`SC2DSCAR v1/v3`) |
| `scar_v6_encode_2d_f32_to_buf` | `native/include/scar_api.h` | C11 / C++20 | Codificador canônico `.scar v6` 2D em buffer |
| `scar_v6_decode_f32_from_buf` | `native/include/scar_codec_internal.h` | C11 / C++20 | Decodificador canônico `.scar v6` 1D/2D com verificação Lei 1 |
| `scar_sfield_v9_max_descriptors` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Limite superior `40u + 29u * num_cycles` de descritores v9 (incl. `CYCLE_MEM_QKV`) |
| `scar_sfield_v9_find_desc` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Busca de descritor `const` por `layer_id` em `.sfield.scar v9` |
| `scar_sfield_v9_find_mut_desc` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Busca de descritor mutável por `layer_id` em `.sfield.scar v9` |
| `scar_sfield_v9_parse_mos_top_k` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Parser seguro de `mos_top_k` imune a `+Inf`/`NaN` UB |
| `scar_sfield_v9_extract_config_and_core_f32` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Extrator + validador único de config e 11 tensores F32 v9 |
| `scar_sfield_v9_validate_f32_desc` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Validador fail-closed de descritor F32 v9 (bounds + alinhamento + finitude) |
| `scar_sfield_v9_validate_e8_scar_op` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Validador fail-closed de operador `E8 + TA/TB 2-bit` v9 |
| `scar_sfield_v9_has_any_mos_desc` | `native/include/scar_operator_core.h` | C11 / C++20 | Varredura $\mathcal{O}(N_{\text{desc}})$ única de presença dos 10 descritores `MoS` em ciclos `0..M-1` |
| `scar_sfield_v9_reconcile_mos_presence` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Reconciliador fail-closed único de flag `SCAR_SFIELD_FLAG_HAS_MOS` vs descritores `MoS` (CPU/Metal/CUDA) |
| `scar_sfield_v9_reconcile_3d_presence` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Reconciliador fail-closed 1:1 único de flag `SCAR_SFIELD_FLAG_HAS_3D` vs descritores `POINT3D_*` (`memcpy` alignment-safe, preserva compat legada `rank==0`) |
| `scar_sfield_v9_validate_mos_bank` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Validador fail-closed de banco `MoS` (5 descritores) v9 |
| `scar_sfield_v9_verify_layout_bytes` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Verificador canônico Lei 1 de `.sfield.scar v9` (wrapper de `_ex`) |
| `scar_sfield_v9_verify_layout_bytes_ex` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Verificador granular Lei 1 (magic/CRC/disjunção/unicidade `layer_id`) |
| `scar_cpu_engine_get_config` | `native/include/scar_api.h` | C11 / C++20 | Acessor TOCTOU-free da configuração carregada em `ScarCpuEngine` |
| `scar_metal_engine_get_config` | `native/include/scar_api.h` | C11 / ObjC++ | Acessor TOCTOU-free da configuração carregada em `ScarMetalEngine` |
| `scar_sci2d_config_validate_tolerances` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Validador fail-closed de `max_rel_err` e `abs_tolerance` |
| `scar_szr6_inspect_version` | `native/include/scar_codec_internal.h` | C11 / C++20 | Discriminador único `SZR6 v1` (`<f4`) vs `SZR6 v2` (`N-D`) |
| `scar_zarr3_nd_verify_v2_bytes` | `native/include/scar_scientific_codec.h` | C11 / C++20 | Verificador fail-closed Lei 1 de container `SZR6 v2` |
| `scar_shard_verify_mmap` | `native/include/scar_api.h` | C11 / C++20 / CUDA | Verificador fail-closed Lei 1 de `.scarshard` `mmap` |
| `scar_stel_pack_train_scalars16` | `native/include/scar_containers.h` | C11 / C++20 / CUDA | Empacotador único do schema de 16 escalares `.stel` (`SCARTEL1`) |
| `scar_stel_create_file` | `native/include/scar_containers.h` | C11 / C++20 / CUDA | Criador atômico de anel de telemetria `.stel` (`SCARTEL1`) |
| `scar_stel_append_frame` | `native/include/scar_containers.h` | C11 / C++20 / CUDA | Append lock-free de frame em anel `.stel` (`CRC32` incremental) |
| `scar_stel_read_latest` | `native/include/scar_containers.h` | C11 / C++20 / CUDA | Leitor fail-closed do frame mais recente de `.stel` |
| `scar_stel_verify_bytes` | `native/include/scar_codec_internal.h` | C11 / C++20 | Verificador fail-closed Lei 1 de cabeçalho e payload `.stel` (`scar_cli.c` + `scar_physics_bench.c`) |
| `uscar_v2_verify_full_bytes` | `native/include/scar_api.h` | C11 / C++20 / CUDA | Verificador completo Lei 1 de cartuchos `.uscar v2` |
| `uscar_v2_verify_header_crc_bytes` | `native/include/scar_codec_internal.h` | C11 / C++20 / ObjC++ | Verificador único de cabeçalho 64B + `hdr_crc32` `.uscar v2` (`scar_uscar_v2.c` + `scar_metal_infer.mm`) |
| `uscar_v2_refresh_bucket_duals` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Atualização de polos duais `2^E` por bucket em `.uscar v2` |
| `uscar_v2_build_bucket_centroids_e8` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Construtor de centroides `Gosset E8` dos buckets `.uscar v2` |
| `uscar_v2_compute_slot_crc` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Computador único de `slot_crc32` (`pole` + `A` + `B`) em `.uscar v2` |
| `uscar_v2_validate_cartridge_slot` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Validador Lei 1 de slot/CRC32 de cartucho `.uscar v2` |
| `uscar_v2_verify_or_create_for_dim` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Verificador/criador fail-closed de dimensão e permissão RW `.uscar v2` |
| `scar_seal_header64_crc32` | `native/include/scar_codec_internal.h` | C11 / C++20 / CUDA | Selagem única fail-closed de header 64B (`payload_crc32` + `hdr_crc32` 60B + `memmove` 64B; `21×` em produção + `scar_test_common.h`/testes) |
| `SCAR_SZR6_V1_FLAG_AUTH` | `native/include/scar_codec_internal.h` | C11 / C++20 | Flag `SZR6 v1` de modo autenticado (`5×` em `scar_zarr3_codec.c`/tests) |
| `SCAR_SZR6_V1_FLAG_RAW` | `native/include/scar_codec_internal.h` | C11 / C++20 | Flag `SZR6 v1` de bypass raw (`5×` em `scar_zarr3_codec.c`/tests) |
| `scar_core_zarr_dtype_elem_bytes` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Largura `{1,2,4,8,16}` dos 14 dtypes `SZR6 v2` (`scar_scientific_nd_zarr.c` + `scar_test_common.h`) |
| `SCAR_SFIELD_MAGIC_V10` | `native/include/scar_containers.h` | C11 / C++20 / CUDA | Magic canônico `"SCARFD10"` do container nativo puro `E8-MultiShell` (`1.250 bpw`) |
| `SCAR_SFIELD_VERSION_V10` | `native/include/scar_containers.h` | C11 / C++20 / CUDA | Versão canônica `10u` do container `SCARFD10` (sem caminho dual legado `v9`) |
| `SCAR_SFIELD_FLAG_KNOWN_MASK` | `native/include/scar_containers.h` | C11 / C++20 / CUDA | Máscara estrita Law-1 `0xFFu` de flags conhecidas em `SCARFD10` (`-8` em bits desconhecidos) |
| `SCAR_SFIELD_FLAG_MOS_DUAL_CONE` | `native/include/scar_containers.h` | C11 / C++20 / CUDA | Flag opt-in `0x40u` de roteamento `MoS` Dual-Cone Antitético em `.sfield.scar` (`SCARFD10`) |
| `SCAR_SFIELD_FLAG_SCACHE_MH` | `native/include/scar_containers.h` | C11 / C++20 / CUDA | Flag opt-in `0x80u` de `SCache` Multi-Head Block-Diagonal (`M5.14b`) em `.sfield.scar` (`SCARFD10`) |
| `scar_sfield_v9_reconcile_mh_presence` | `native/include/scar_operator_core.h` | C11 / C++20 / CUDA | Reconciliador fail-closed 1:1 de `SCAR_SFIELD_FLAG_SCACHE_MH` + geometria `d_bus==d_key==64*G` + `CYCLE_MEM_QKV(m)` (`M5.14b`, alignment-safe) |
| `scar_promote_and_grow_v9_ex` | `native/include/scar_api.h` | C11 / C++20 / CUDA | Expansão/promoção geodésica isométrica 7-eixos com `target_num_mem_stages` (`Gate Iso-MH4`, `M5.14b`) |
| `SCAR_MOE_MAX_TOPK` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto canônico `8u` de MoE Top-K para PoC externa (`SCAR_MOS_MAX_TOPK = 4u` soberano intocado) |
| `SCAR_QW4_VACUUM_TOKEN_SENTINEL` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Sentinela `0xFFFFFFFFu` de vácuo/abstenção epistêmica em vocabulários `uint32_t` (`V=248320`) |
| `SCAR_QW4_RECENT_RING_CAP` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Capacidade fixa `64u` do anel anti-loop recente de tokens Qw4 (`scar_qw4_engine_cpu.c` + `scar_qw4_metal.mm` + `scar_infer_shaders.metal`) |
| `SCAR_QW4_MIN_RING_LEN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Piso canônico `4u` da capacidade do `SlidingRing` SCache Qw4 (`scar_qw4_engine.h` + `scar_qw4_infer.c` + testes) |
| `SCAR_QW4_MAX_RING_LEN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto canônico `512u` da capacidade do `SlidingRing` SCache Qw4 (`scar_qw4_engine.h` + `scar_qw4_engine_cpu.c` + `scar_infer_shaders.metal` + `scar_qw4_infer.c`) |
| `SCAR_QW4_MAX_BIORTH_SLOTS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto canônico `256u` da roda dupla biortogonal SCache Qw4 (`scar_qw4_engine.h` + `scar_qw4_engine_cpu.c` + `scar_infer_shaders.metal`) |
| `SCAR_QW4_MAX_HEAD_DIM` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto canônico `1024u` de `head_dim` QSA/SCache GQA (`scar_qw4_engine.h` + `scar_infer_shaders.metal`) |
| `SCAR_QW4_SAMP_NUM_TGS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Grade canônica `64u` TGs para estágios paralelos 1–2 do sampler `Tsallis-1.5` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm` + testes) |
| `SCAR_QW4_SAMP_MAX_CANDS` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Capacidade SRAM `1024u` de candidatos filtrados no sampler `Tsallis-1.5` com fallback full-vocab (`scar_infer_shaders.metal` + `scar_qw4_metal.mm` + testes) |
| `SCAR_QW4_PREFILL_MAX_BATCH` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Teto canônico `32u` de lote de prompt prefill Wave C (`scar_infer_shaders.metal` + `scar_qw4_metal.mm` + testes) |
| `SCAR_QW4_GEMM_TM` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Largura de micro-tile de tokens `8u` para `k_qw4_block_gemm` + `k_qw4_moe_group_sort` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm` + testes) |
| `SCAR_QW4_RAW_GEMM_TM` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Largura de micro-tile de tokens `4u` para `k_qw4_raw_f16_gemm` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm` + testes) |
| `SCAR_QW4_MOE_MAX_ASSIGN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Capacidade fixa `256u` (`32 * 8`) de atribuições MoE por lote (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `SCAR_QW4_MOE_IND_PREP_GU` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice indireto `0u` de `k_qw4_gemv_prep_tiles` MoE `gate_up` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `SCAR_QW4_MOE_IND_SCAR_GU` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice indireto `1u` de `k_qw4_gemv_prep_scar` MoE `gate_up` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `SCAR_QW4_MOE_IND_GU` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice indireto `2u` de `k_qw4_block_gemm` MoE `gate_up` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `SCAR_QW4_MOE_IND_ACT` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice indireto `3u` de `k_qw4_elem_op` porta $C^1$ MoE (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `SCAR_QW4_MOE_IND_PREP_DN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice indireto `4u` de `k_qw4_gemv_prep_tiles` MoE `down` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `SCAR_QW4_MOE_IND_SCAR_DN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice indireto `5u` de `k_qw4_gemv_prep_scar` MoE `down` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `SCAR_QW4_MOE_IND_DN` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Índice indireto `6u` de `k_qw4_block_gemm` MoE `down` (`scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `scar_core_qw4_gemv_tile_w` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Largura canônica de tile Block-GEMV (`64` ou `fwht_width` em `FWHT_WIDE`, `scar_qw4_engine_cpu.c` + `scar_infer_shaders.metal` + `scar_qw4_metal.mm`) |
| `scar_qw4_validate_moe_slab` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Validador Law-1 de `LayerMoESlab` contíguo (`< 2 GiB`, spans disjuntos, sem `(expert_id, proj_kind)` duplicado) |
| `scar_qw4_view_bind` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Binder fail-closed Law-1 + dual CRC32 + alinhamento 16 KiB do container `SCARQW41` |
| `scar_qw4_view_find_tensor` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Busca alignment-safe por `tensor_id` em `ScarQw4View` |
| `scar_qw4_writer_begin` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Abertura atômica (`scar_open_unique_tmp_fd`, `O_EXCL`/`O_NOFOLLOW`) do escritor streaming `SCARQW41` |
| `scar_qw4_writer_append_tensor` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Append 64B-alinhado com CRC32 incremental e validação `LayerMoESlab` no escritor `SCARQW41` |
| `scar_qw4_writer_commit` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Selagem 16 KiB + `hdr_crc32` + `fsync` + `rename` atômico do escritor `SCARQW41` |
| `scar_engram_view_bind` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Binder fail-closed 64-bit Law-1 do container `SCARENG1` (`E8` `20 B/row` / `E8-MS` `24 B/row`, zero `% 0`) |
| `scar_engram_encode_row_f32` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Codificador Block-64 `E8`/`E8-MS` + `signs64` + escala `FP16` de linha `SCARENG1` |
| `scar_engram_decode_row_o1_f32` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Decodificador O(1) alignment-safe Law-8 (`scar_ld_u16`, `FWHT-64` normalizado + `signs64`) de `SCARENG1` |
| `scar_engram_pack_to_buf` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Empacotador fail-closed com dual CRC32 e auto-validação do container `SCARENG1` |
| `scar_bpe_pack_to_buf` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Empacotador 64B-alinhado `uint32_t` com dual CRC32 do container `SCARBPE1` |
| `scar_bpe_view_bind` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Binder Law-1 de `SCARBPE1` (offsets não-decrescentes com suporte a lacunas finais, rejeita tokens vazios em merges, self-loop e pares duplicados) |
| `scar_bpe_decode_tokens` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Decodificador overflow-safe `uint32_t[] -> bytes` sobre `ScarBpeView` |
| `scar_bpe_encode_bytes` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Codificador determinístico `bytes -> uint32_t[]` com tabela hash de merges sobre `ScarBpeView` |
| `scar_safetensors_bind` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Parser puro C11 RFC-8259 (profundidade `<= 32`, `<= 64 MiB`) + Law-1 disjunção de `safetensors` |
| `scar_safetensors_open_mmap` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Abertura `mmap` segura (`scar_mmap_open`) + bind de arquivo `.safetensors` |
| `scar_safetensors_close` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Liberação segura de `ScarSafetensorsView` (`tensors` + `munmap`) |
| `scar_safetensors_find` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Busca exata por nome de tensor em `ScarSafetensorsView` |
| `scar_safetensors_read_f32` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Leitor Law-8 alignment-safe para `BF16`/`F16`/`F32`/`F64`/`F8_E4M3`/`F8_E5M2`/`I64`..`BOOL` |
| `scar_bv6_block_scale` | `native/include/scar_scientific_codec.h` | C11 / C++20 / CUDA | Leitor alignment-safe de escala por bloco `SC2DSCAR v2` (`FP16_SCALES` ou `FP32`, `scar_scientific_2d.c` + testes) |
| `scar_qw4_writer_abort` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Limpeza segura + `unlink` de tmp em falha do escritor `SCARQW41` (`scar_qw4_containers.c` + `scar-qw4-convert`) |
| `scar_bpe_token_bytes` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Consulta O(1) de bytes por `token_id` em `ScarBpeView` (`scar_qw4_containers.c` + `scar-qw4-convert` + testes) |
| `scar_safetensors_dtype_bytes` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Largura em bytes dos dtypes `safetensors` (`scar_safetensors.c` + testes) |
| `scar_qw4_make_tensor_id` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Mapeamento bijetivo não-nulo `(layer_idx, sub_id) -> uint32_t tensor_id` |
| `scar_qw4_sub_allows_raw_f16_mat` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Allowlist canônica fail-closed dos 4 `sub_id` (`DN_IN_{A,B}`, `QSA_{K,V}_PROJ`) elegíveis a `RAW_FP16` dual (`scar-qw4-convert` + C99 + Metal + testes) |
| `ScarMoeSlabEntryInput` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Entrada de blob `SC2DSCAR v2` para empacotamento em `LayerMoESlab` contíguo |
| `scar_qw4_pack_moe_slab_to_buf` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Empacotador `< 2 GiB` 64B-alinhado + auto-validador de `LayerMoESlab` (`scar_qw4_containers.c` + `scar-qw4-convert` + testes) |
| `ScarEngramStreamWriter` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Escritor streaming atômico 64-bit `SCARENG1` (`O_EXCL`/`O_NOFOLLOW` + CRC32 incremental + `fsync` + `rename`) |
| `scar_engram_writer_begin` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Inicialização atômica do escritor streaming `SCARENG1` (metadados 64B-alinhados + `lstat` anti-symlink) |
| `scar_engram_writer_append_rows_f32` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Append paralelo (`scar_parallel_chunks_run`) em blocos de 1024 linhas `E8`/`E8-MS` + CRC32 incremental |
| `scar_engram_writer_commit` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Selagem fail-closed (`rows_written == num_entries`, pad 64B, dual CRC32, `lseek(0)`, `fsync`, `rename`) |
| `scar_engram_writer_abort` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Limpeza segura + `unlink` de tmp em falha do escritor streaming `SCARENG1` |
| `scar_bpe_convert_hf_tokenizer_json` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Conversor offline `tokenizer.json -> SCARBPE1` (GPT-2 inverse `U+0100->0x00`, `added_tokens` raw UTF-8, `["a","b"]` & `"a b"`, lacunas) |
| `scar_safetensors_read_slice_f32` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Leitor alignment-safe de fatia arbitrária `[elem_offset .. +elem_count)` em `ScarSafetensorsView` (`scar_safetensors.c` + `scar-qw4-convert` + testes) |
| `scar_safetensors_read_i64` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Leitor exato 64-bit `I64` (`> 2^24` sem perda FP32, `scar_ld_le_i64`, fail-closed fora de `SCAR_ST_DT_I64`) |
| `ScarJsonCursor` | `native/include/scar_codec_internal.h` | C11 / C++20 | Cursor do micro-lexer RFC-8259 offline compartilhado por `safetensors`, `tokenizer.json`, `config.json` e `index.json` |
| `scar_json_skip_ws` | `native/include/scar_codec_internal.h` | C11 / C++20 | Avanço de espaços RFC-8259 sobre `ScarJsonCursor` |
| `scar_json_parse_string` | `native/include/scar_codec_internal.h` | C11 / C++20 | Parser de string JSON com decodificação UTF-8/surrogates e modo NUL-safe (`allow_nul`) |
| `scar_json_parse_u64` | `native/include/scar_codec_internal.h` | C11 / C++20 | Parser overflow-safe de inteiro JSON `uint64_t` |
| `scar_json_parse_bool` | `native/include/scar_codec_internal.h` | C11 / C++20 | Parser de booleano JSON (`true`/`false`) |
| `scar_json_skip_value` | `native/include/scar_codec_internal.h` | C11 / C++20 | Skipper recursivo com limite de profundidade `<= 32` sobre `ScarJsonCursor` |
| `scar_hash_bytes_fnv1a64` | `native/include/scar_codec_internal.h` | C11 / C++20 | Hash FNV-1a 64-bit + `scar_core_splitmix64` compartilhado por tabelas `SCARBPE1` e `scar-qw4-convert` |
| `scar_core_engram_ngram_hash_u64` | `native/include/scar_math_2e_core.inc` | C11 / C++20 / CUDA / MSL | Hash determinístico 64-bit de N-grama PLE/Engram (`scar_qw4_engine_cpu.c` + `scar_qw4_metal.mm` + `test_c99_phase0.c`) |
| `scar_qw4_view_get_desc` | `native/include/scar_qw4_containers.h` | C11 / C++20 | Leitor indexado alignment-safe de descritor `SCARQW41` (`scar_qw4_engine_cpu.c` + `scar_qw4_metal.mm` + `test_c99_phase0.c`) |
| `ScarQw4EngineConfig` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Configuração pública unificada dos motores Qwen4-SCache C99 e Apple Metal Zero-Copy |
| `ScarQw4ModelInfo` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Metadados públicos de topologia (DeltaNet, SCache MH, MoE, HC, PLE, `.uscar v2`) dos motores Qwen4-SCache |
| `ScarQw4StepMetrics` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Telemetria pública por token (`chosen_token`, `is_vacuum`, `uscar_hits`, `delta_bytes == 0`) |
| `scar_qw4_default_engine_config` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Inicializador canônico de `ScarQw4EngineConfig` (`scar_qw4_engine_cpu.c` + `scar_qw4_metal.mm` + `scar_qw4_infer.c` + testes) |
| `scar_qw4_validate_engine_config` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Validador fail-closed único de `ScarQw4EngineConfig` (`scar_qw4_engine_cpu.c` + `scar_qw4_metal.mm`) |
| `scar_qw4_validate_deltanet_geom` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Validador único de geometria GQA DeltaNet (`kd == vd`, `nv % nk == 0`, C99 + Metal Marco 3) |
| `scar_qw4_validate_final_hc` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Validador fail-closed único de `hyper_connection_mixer` raiz (`FINAL_HC`) vs `final_norm` (`scar_qw4_engine_cpu.c` + `scar_qw4_metal.mm` + testes) |
| `scar_qw4_decode_engram_step_f32` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Decodificador O(1) de passo `SCARENG1` (`ple_tok_hist -> e_cat`, `scar_qw4_engine_cpu.c` + `scar_qw4_metal.mm`) |
| `scar_qw4_cpu_block_gemv_f32` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Block-GEMV ortogonal-adjunto de referência C99 sobre `SC2DSCAR v2` estendido |
| `scar_qw4_cpu_open` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Abertura fail-closed do motor C99 Qwen4-SCache (`scar_qw4_engine_cpu.c` + `scar_qw4_infer.c` + testes) |
| `SCAR_QW4_STEP_SKIP_READOUT` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Flag `0x0001u` para pular `lm_head` + sampler em tokens intermediários de prefill preservando estado $\mathcal{O}(1)$ idêntico |
| `scar_qw4_validate_step_flags` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Validador fail-closed único de `step_flags` + `out_logits_opt` compartilhado por C99 e Metal |
| `scar_qw4_validate_prefill_args` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Pré-validador atômico fail-closed de `token_ids[0..count-1] < vocab_size` + `step_flags` compartilhado por C99 e Metal antes de qualquer mutação |
| `scar_qw4_cpu_step_token_ex` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Passo $\mathcal{O}(1)$ C99 com flags (`SCAR_QW4_STEP_SKIP_READOUT`, `scar_qw4_engine_cpu.c` + `scar_qw4_infer.c` + testes) |
| `scar_qw4_cpu_prefill_tokens` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Prefill em lote C99 atômico (`scar_qw4_engine_cpu.c` + `scar_qw4_infer.c` + testes) |
| `scar_qw4_cpu_step_token` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Passo $\mathcal{O}(1)$ por token do motor C99 Qwen4-SCache (`scar_qw4_engine_cpu.c` + `scar_qw4_infer.c` + testes) |
| `scar_qw4_cpu_close` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Encerramento seguro do motor C99 Qwen4-SCache |
| `scar_qw4_cpu_clear_recent_tokens` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Limpeza O(1) exclusiva do anel anti-loop recente C99 (preserva SCache/DeltaNet/PLE/step_idx; `scar_qw4_engine_cpu.c` + `scar_qw4_infer.c` + Gate 29) |
| `scar_qw4_metal_open` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Abertura multi-window Zero-Copy do motor Apple Metal Qwen4-SCache (`scar_qw4_metal.mm` + `scar_qw4_infer.c` + Gate 27) |
| `scar_qw4_metal_step_token_ex` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Passo $\mathcal{O}(1)$ Metal com flags (`SCAR_QW4_STEP_SKIP_READOUT`, `scar_qw4_metal.mm` + `scar_qw4_infer.c` + Gate 27) |
| `scar_qw4_metal_prefill_tokens` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Prefill em lote Metal Wave C (`B <= 32`, weight-reuse GEMM + Zero-Sync indirect MoE + pin-safe LRU sub-waves, `scar_qw4_metal.mm` + `scar_qw4_infer.c` + Gate 27) |
| `scar_qw4_metal_step_token` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Passo Zero-Sync (1 `MTLCommandBuffer`/token) do motor Metal Qwen4-SCache |
| `scar_qw4_metal_close` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Encerramento Law-10 ARC do motor Metal Qwen4-SCache |
| `scar_qw4_metal_clear_recent_tokens` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Limpeza O(1) exclusiva do anel anti-loop recente Metal (preserva SCache/DeltaNet/PLE/step_idx; `scar_qw4_metal.mm` + `scar_qw4_infer.c` + Gate 27) |
| `ScarQw4MetalLruStats` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Telemetria transparente de Modo Budgeted MoE Expert LRU (`enabled`, `wired_zc_bytes`, `pool_bytes`, `pool_slots`, `hits/misses/evictions`) |
| `scar_qw4_metal_get_lru_stats` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Consulta de estatísticas do Budgeted MoE Expert LRU Metal (`scar_qw4_metal.mm` + `scar_qw4_infer.c` + Gate 27) |
| `scar_qw4_metal_block_gemv_f32` | `native/include/scar_qw4_engine.h` | C11 / C++20 | Block-GEMV Metal standalone sobre `SC2DSCAR v2` estendido (`scar_qw4_metal.mm` + Gate 27) |

### Estado 2 — Uso Único (`<= 1` uso direto ou `1` TU local, Alvo de Promoção Definido)
| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `scar_write_buffer_atomic_excl` | `native/include/scar_codec_internal.h` | Já em `scar_codec_internal.h` (`link(tmp, dst)` exclusivo com `(st_dev, st_ino)` pré-publicação, `1×` em `scar_uscar_v2.c`) |
| `uscar_v2_create_file_excl` | `native/include/scar_codec_internal.h` | Já em `scar_codec_internal.h` (criação atômica exclusiva de `.uscar v2` sem clobber `rename()`, `1×` em `scar_train_main.cu`) |
| `scar_titan_cuda_engine_get_uscar_caps` | `native/include/scar_api.h` | Já na C ABI pública (`scar_api.h` / `uvv_titan_engine.cu`; consulta TOCTOU-free de `num_buckets`/`max_leaf_cap` do `.uscar v2` mapeado, `1×` em `scar_train_main.cu`) |
| `scar_v6_emit_raw_bypass_common` | `native/src/c99/scar_container.c` | `native/include/scar_codec_internal.h` (se `scar_scientific_2d.c` passar a emitir bypass `.scar v6` v3) |
| `scar_v6_blk_geom` | `native/src/c99/scar_container.c` | `native/include/scar_codec_internal.h` (geometria de bloco-64 `.scar v6` 2D, `2×` local em `scar_container.c`) |
| `scar_v6_eval_scar_blk64` | `native/src/c99/scar_container.c` | `native/include/scar_codec_internal.h` (avaliador de bloco-64 ternário `.scar v6` 2D v1/v3, `2×` local em `scar_container.c`) |
| `scar_v6_compact_spikes_inplace` | `native/src/c99/scar_container.c` | `native/include/scar_codec_internal.h` (compactação in-place de spikes `.scar v6` 1D/2D v3, `2×` local em `scar_container.c`) |
| `scar_v9_reserve_model_descriptors` | `native/src/c99/scar_container.c` | `native/include/scar_codec_internal.h` (se outro construtor de `.sfield.scar v9` surgir) |
| `scar_seed_collinear_qk_vacuum_v_mem_qkv` | `native/src/c99/scar_container.c` | `native/include/scar_codec_internal.h` (semente colinear `Q==K` + vácuo `V=0x00` para estágios internos recém-crescidos `Gate Iso-MH4`, `1×` local em `scar_container.c`) |
| `scar_seed_expanded_mh_inner_new_heads` | `native/src/c99/scar_container.c` | `native/include/scar_codec_internal.h` (semente colinear `Q==K` + vácuo `V=0x00` para cabeças novas `h >= H0` de estágios expandidos `Gate Iso-MH4`, `1×` local em `scar_container.c`) |
| `scar_sci2d_ruiz_equilibrate_axis_f64` | `native/src/c99/scar_scientific_2d.c` | `native/include/scar_codec_internal.h` (loop local 1-eixo delegando a `scar_sci2d_ruiz_equilibrate_elem_f64`, `4×` local em `scar_scientific_2d.c`) |
| `scar_sci2d_run_quantize_pass` | `native/src/c99/scar_scientific_2d.c` | `native/include/scar_codec_internal.h` (despacho local unificado GPU/CPU de quantização Pass 1 & Pass 2, `2×` local em `scar_scientific_2d.c`) |
| `scar_sci2d_eval_scar_mat_worker` | `native/src/c99/scar_scientific_2d.c` | `native/include/scar_codec_internal.h` (worker paralelo `O(eff_rank * numel)` de avaliação `s_cur` no refit `gamma_ranks`, `1×` local em `scar_scientific_2d.c`) |
| `scar_sci2d_gamma_refit_row_worker` | `native/src/c99/scar_scientific_2d.c` | `native/include/scar_codec_internal.h` (worker paralelo de soma de linha do refit `gamma_ranks` `1T == MT` bit-exato, `1×` local em `scar_scientific_2d.c`) |
| `scar_sci2d_gamma_update_scur_worker` | `native/src/c99/scar_scientific_2d.c` | `native/include/scar_codec_internal.h` (worker paralelo de atualização incremental `s_cur += delta_g * b * a`, `1×` local em `scar_scientific_2d.c`) |
| `scar_sci2d_next_blk_sp_mask` | `native/src/c99/scar_scientific_2d.c` | `native/include/scar_codec_internal.h` (helper local `static inline` de máscara 64-bit de spikes por bloco-64, `4×` local em `scar_scientific_2d.c`) |
| `scar_sci2d_prep_masked_blk64` | `native/src/c99/scar_scientific_2d.c` | `native/include/scar_codec_internal.h` (helper local `static inline` de preenchimento de bloco-64 mascarado por spikes com média finita, `3×` local em `scar_scientific_2d.c`) |
| `scar_sci2d_post_spike_refine_row_worker` | `native/src/c99/scar_scientific_2d.c` | `native/include/scar_codec_internal.h` (worker paralelo pós-spike monotônico `L2+L_inf` em `FP64`: guarda `zero-scar` por linha + re-quantização mascarada de blocos `1×64` em `SC2DSCAR v2`, `1×` local em `scar_scientific_2d.c`) |
| `scar_nd_synth_slice_worker` | `native/src/c99/scar_scientific_nd_zarr.c` | `native/include/scar_codec_internal.h` (worker paralelo de síntese espectral 3D `SCARNDv1`, `2×` local em encode/decode) |
| `SCAR_ZND_FLAG_KNOWN_MASK` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (máscara `0x007Fu` de validação `SZR6 v2`; `1×` em `scar_scientific_nd_zarr.c`) |
| `scar_bv6_u8_offset_or` | `native/include/scar_scientific_codec.h` | Já em `scar_scientific_codec.h` (helper interno de offset `uint8_t` bounds-checked de `ScarBlockViewV6`, `8×` interno em `scar_scientific_codec.h`) |
| `scar_bv6_row_exp2` | `native/include/scar_scientific_codec.h` | Já em `scar_scientific_codec.h` (oráculo exclusivo de teste em `test_scar_scientific_adversarial.c`/`test_titan_cuda.cu`, `0` chamadores de produção) |
| `ScarQw4SubId` | `native/include/scar_qw4_containers.h` | Já em `scar_qw4_containers.h` (enum canônico de sub-IDs `SCARQW41`) |
| `scar_json_parse_i64` | `native/include/scar_codec_internal.h` | Já em `scar_codec_internal.h` (parser overflow-safe JSON `int64_t` em `scar_safetensors.c`; promover no 2º chamador direto) |
| `scar_titan_cuda_engine_get_config` | `native/include/scar_api.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_titan_cuda_set_exec_thresholds` | `native/include/scar_api.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_titan_cuda_set_cycle_chunk_pulses` | `native/include/scar_api.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_titan_cuda_set_fast_1slice` | `native/include/scar_api.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_titan_cuda_estimate_train_arena_bytes` | `native/include/scar_api.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_QW4_STEP_KNOWN_MASK` | `native/include/scar_qw4_engine.h` | Já em `scar_qw4_engine.h` (máscara `0x0001u` usada exclusivamente por `scar_qw4_validate_step_flags`) |
| `SCAR_QW4_SAMP_FILTER_MARGIN_F32` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (margem `2.0001f` do filtro exato `(z - zmax) >= -2.0001f` em `k_qw4_tsallis15_stage2`) |
| `SCAR_QW4_MOE_IND_COUNT` | `native/include/scar_math_2e_core.inc` | Já em `scar_math_2e_core.inc` (contagem canônica `7u` de slots `ScarGpuIndirectArgs` em `scar_qw4_metal.mm`) |

### Estado 3 — Dívida DRY Aberta
- **0 itens.**
