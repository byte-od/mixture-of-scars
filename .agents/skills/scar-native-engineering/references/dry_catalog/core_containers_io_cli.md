# Catálogo DRY — Core — Containers `mmap`/Lei 1, `.uscar v2`, `.stel`, I/O Atômico `O_EXCL`, `scar_cli_args.h` & `scar_test_common.h`

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `CORE5`** · **`238` Estado 1 + `16` Estado 2 = `254` símbolos (`0` Estado 3)**

### Estado 1 — Canônico Compartilhado (`>= 2` usos ativos)

| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `scar_metal_is_available` | `native/include/core/scar_api.h` | `C/ObjC++` | API pública de disponibilidade Metal do codec (`libscar_codec_metal`) |
| `scar_titan_metal_is_available` | `native/include/core/scar_api.h` | `C/ObjC++` | API pública de disponibilidade Metal do motor Titan (`libscar_titan_metal`) |
| `scar_crc32_compute` | `native/include/core/scar_containers.h` | C/C++/CUDA | CRC32 IEEE 802.3 canônico de todos os containers |
| `scar_crc32_shift_zeros` | `native/include/core/scar_math_2e.h` | C/C++ | Deslocamento $\text{GF}(2)$ de CRC32 sobre zeros à direita |
| `scar_crc32_delta_region` | `native/include/core/scar_math_2e.h` | C/C++ | Atualização incremental $\text{GF}(2)$ de CRC32 (`< 1 ms` GDPR wipe) |
| `scar_spans64_verify_disjoint` | `native/include/core/scar_math_2e.h` | C/C++ | Validador global Lei 1 de intervalos disjuntos 64-bit |
| `scar_pack_golden_exec_caps` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Empacotador de capacidades `f2_max_patch_bytes`/`wy_chunk_size` em `SCARFD10` |
| `scar_unpack_golden_exec_caps` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Desempacotador de capacidades de execução em `GOLDEN_U_LANG` `SCARFD10` |
| `SCAR_BIORTH_MAX_BUCKETS` | `native/include/core/scar_math_2e.h` | C/C++/CUDA | Limite canônico `64u` de `biorth_buckets` em `.sfield.scar v10 (SCARFD10)` e CLI |
| `SCAR_V6_2D_V3_ROW_DEQ_IDX` | `native/include/core/scar_containers.h` | C/C++ | Índice `0u` de metadado `row_deq` no cabeçalho `.scar v6` 2D v3 |
| `SCAR_V6_2D_V3_GAMMA_OFF_IDX` | `native/include/core/scar_containers.h` | C/C++ | Índice `1u` de offset `gamma` per-rank no cabeçalho `.scar v6` 2D v3 |
| `SCAR_V6_2D_V3_PADDED_COLS_IDX` | `native/include/core/scar_containers.h` | C/C++ | Índice `2u` de `padded_cols` no cabeçalho `.scar v6` 2D v3 |
| `SCAR_ND_MAX_DIMS` | `native/include/core/scar_math_2e_core.inc` | All | Posto dimensional máximo `32u` de containers `SCARNDv1` / `SZR6 v2` |
| `SCAR_ND_MAX_D0` | `native/include/core/scar_math_2e_core.inc` | All | Limite espectral `2048u` do eixo `d0` de `SCARNDv1` |
| `SCAR_ND_FLAG_ZERO_FIBER` | `native/include/core/scar_math_2e_core.inc` | All | Flag `0x01u` de máscara de fibras nulas `SCARNDv1` |
| `SCAR_ND_FLAG_NAN_FIBER` | `native/include/core/scar_math_2e_core.inc` | All | Flag `0x02u` de máscara de fibras 100% `NaN` `SCARNDv1` |
| `SCAR_ND_FLAG_HAS_SPIKES3D` | `native/include/core/scar_math_2e_core.inc` | All | Flag `0x04u` de spikes 3D bit-exatos `SCARNDv1` |
| `SCAR_ND_FLAG_RAW_BYPASS` | `native/include/core/scar_math_2e_core.inc` | All | Flag `0x08u` de bypass bruto 0-ULP `SCARNDv1` |
| `SCAR_ND_FLAG_POPCNT_NANMASK` | `native/include/core/scar_math_2e_core.inc` | All | Flag `0x10u` de máscara POPCNT voxel-wise de `NaN` parcial em `t` (`SCARNDv1`) |
| `SCAR_ND_FLAG_KNOWN_MASK` | `native/include/core/scar_math_2e_core.inc` | All | Máscara `0x1Fu` de flags válidas `SCARNDv1` |
| `scar_popcnt_section_bytes_u64` | `native/include/core/scar_operator_core.h` | C/C++/CUDA | Cálculo overflow-safe de tamanho de seção POPCNT (`8 + dir*8 + active*8 + dir*4`) |
| `scar_popcnt_validate_header_bounds` | `native/include/core/scar_operator_core.h` | C/C++/CUDA | Validação fail-closed Law-1 de cabeçalho e bounds de seção POPCNT |
| `scar_popcnt_prefix_lookup` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Lookup O(1) alignment-safe de bitmask POPCNT (`SC2DSCAR v2` + `SCARNDv1`) |
| `scar_popcnt_reserve_section` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Reserva 64B-alinhada de seção POPCNT (`SC2DSCAR v2` + `SCARNDv1`) |
| `scar_popcnt_write_section` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Escritor alignment-safe de seção POPCNT (`SC2DSCAR v2` + `SCARNDv1`) |
| `scar_popcnt_validate_section` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Validador Law-1 de cabeçalho/bounds + registro de `ScarSpan64` de seção POPCNT (`SC2DSCAR v2` + `SCARNDv1`) |
| `scar_popcnt_validate_dir_strict` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Validador estrito de diretório POPCNT (trailing bits + prefixos monotônicos + total `active_cnt`) |
| `SCAR_ZARR_DT_BOOL` | `native/include/core/scar_math_2e_core.inc` | All | Código canônico `0u` de `BOOL` em `SZR6 v2` (`ScarZarrDtype` delega) |
| `SCAR_ZARR_DT_I8` | `native/include/core/scar_math_2e_core.inc` | All | Código canônico `1u` de `I8` em `SZR6 v2` |
| `SCAR_ZARR_DT_I16` | `native/include/core/scar_math_2e_core.inc` | All | Código canônico `2u` de `I16` em `SZR6 v2` |
| `SCAR_ZARR_DT_I32` | `native/include/core/scar_math_2e_core.inc` | All | Código canônico `3u` de `I32` em `SZR6 v2` |
| `SCAR_ZARR_DT_I64` | `native/include/core/scar_math_2e_core.inc` | All | Código canônico `4u` de `I64` em `SZR6 v2` |
| `SCAR_ZARR_DT_U8` | `native/include/core/scar_math_2e_core.inc` | All | Código canônico `5u` de `U8` em `SZR6 v2` |
| `SCAR_ZARR_DT_U16` | `native/include/core/scar_math_2e_core.inc` | All | Código canônico `6u` de `U16` em `SZR6 v2` |
| `SCAR_ZARR_DT_U32` | `native/include/core/scar_math_2e_core.inc` | All | Código canônico `7u` de `U32` em `SZR6 v2` |
| `SCAR_ZARR_DT_U64` | `native/include/core/scar_math_2e_core.inc` | All | Código canônico `8u` de `U64` em `SZR6 v2` |
| `SCAR_ZARR_DT_F16` | `native/include/core/scar_math_2e_core.inc` | All | Código canônico `9u` de `F16` em `SZR6 v2` |
| `SCAR_ZARR_DT_F32` | `native/include/core/scar_math_2e_core.inc` | All | Código canônico `10u` de `F32` em `SZR6 v2` |
| `SCAR_ZARR_DT_F64` | `native/include/core/scar_math_2e_core.inc` | All | Código canônico `11u` de `F64` em `SZR6 v2` |
| `SCAR_ZARR_DT_C64` | `native/include/core/scar_math_2e_core.inc` | All | Código canônico `12u` de `C64` em `SZR6 v2` |
| `SCAR_ZARR_DT_C128` | `native/include/core/scar_math_2e_core.inc` | All | Código canônico `13u` de `C128` em `SZR6 v2` |
| `SCAR_ZND_FLAG_RAW_CHUNK` | `native/include/core/scar_math_2e_core.inc` | All | Flag `0x0001u` de chunk bruto 0-ULP em `SZR6 v2` (`ScarZarr3NdHeaderV2.zflags`) |
| `SCAR_ZND_FLAG_AUTH_V64` | `native/include/core/scar_math_2e_core.inc` | All | Flag `0x0002u` de autenticação 64-bit em `SZR6 v2` (`ScarZarr3NdHeaderV2.zflags`) |
| `SCAR_ZND_FLAG_BIG_ENDIAN` | `native/include/core/scar_math_2e_core.inc` | All | Flag `0x0004u` de ordenação big-endian em `SZR6 v2` (`ScarZarr3NdHeaderV2.zflags`) |
| `SCAR_ZND_FLAG_ND_TUCKER` | `native/include/core/scar_math_2e_core.inc` | All | Flag `0x0008u` de decomposição Tucker N-D em `SZR6 v2` (`ScarZarr3NdHeaderV2.zflags`) |
| `SCAR_ZND_FLAG_F64_EXP2E` | `native/include/core/scar_math_2e_core.inc` | All | Flag `0x0010u` de expoente FP64 `2^E` em `SZR6 v2` (`ScarZarr3NdHeaderV2.zflags`) |
| `SCAR_ZND_FLAG_F64_PATCH` | `native/include/core/scar_math_2e_core.inc` | All | Flag `0x0020u` de patches FP64 exatos em `SZR6 v2` (`ScarZarr3NdHeaderV2.zflags`) |
| `SCAR_ZND_FLAG_EXACT_ELEM_U64` | `native/include/core/scar_math_2e_core.inc` | All | Flag `0x0040u` de transporte lossless `uint64_t` bit-exato em `SZR6 v2` (`ScarZarr3NdHeaderV2.zflags`) |
| `SCAR_MMAP_VIEW_INIT` | `native/include/core/scar_containers.h` | C/C++/CUDA | Inicializador literal sentinela `{NULL/nullptr, 0u, -1, 0}` prevenindo `close(0)` |
| `scar_mmap_view_init` | `native/include/core/scar_containers.h` | C/C++/CUDA | Inicializador seguro (`fd = -1`) de `ScarMmapView` |
| `scar_mmap_adopt_fd` | `native/include/core/scar_containers.h` | C/C++/CUDA | Adoção `mmap` zero-TOCTOU de descritor regular já validado |
| `scar_mmap_open` | `native/include/core/scar_containers.h` | C/C++/CUDA | Abertura `mmap` segura (regular file only, sem symlink-race) |
| `scar_mmap_close` | `native/include/core/scar_containers.h` | C/C++/CUDA | Fechamento seguro `munmap` + `close` de `ScarMmapView` |
| `scar_v6_max_encoded_bytes` | `native/include/core/scar_codec_internal.h` | C/C++ | Capacidade máxima determinística de container `.scar v6` 1D |
| `scar_v6_encode_f32_to_buf` | `native/include/core/scar_codec_internal.h` | C/C++ | Codificador canônico `.scar v6` 1D em buffer |
| `scar_v6_max_encoded_2d_bytes` | `native/include/core/scar_api.h` | C/C++ | Capacidade máxima determinística de container `.scar v6` 2D (`SC2DSCAR v1/v3`) |
| `scar_v6_encode_2d_f32_to_buf` | `native/include/core/scar_api.h` | C/C++ | Codificador canônico `.scar v6` 2D em buffer |
| `scar_v6_decode_f32_from_buf` | `native/include/core/scar_codec_internal.h` | C/C++ | Decodificador canônico `.scar v6` 1D/2D com verificação Lei 1 |
| `scar_sfield_v9_max_descriptors` | `native/include/core/scar_operator_core.h` | C/C++/CUDA | Limite superior `40u + 29u * num_cycles` de descritores `SCARFD10` (incl. `CYCLE_MEM_QKV`) |
| `scar_sfield_v9_find_desc` | `native/include/core/scar_operator_core.h` | C/C++/CUDA | Busca de descritor `const` por `layer_id` em `.sfield.scar v10 (SCARFD10)` |
| `scar_sfield_v9_find_mut_desc` | `native/include/core/scar_operator_core.h` | C/C++/CUDA | Busca de descritor mutável por `layer_id` em `.sfield.scar v10 (SCARFD10)` |
| `scar_sfield_v9_parse_mos_top_k` | `native/include/core/scar_operator_core.h` | C/C++/CUDA | Parser seguro de `mos_top_k` imune a `+Inf`/`NaN` UB |
| `scar_sfield_v9_extract_config_and_core_f32` | `native/include/core/scar_operator_core.h` | C/C++/CUDA | Extrator + validador único de config e 11 tensores F32 `SCARFD10` |
| `scar_sfield_v9_validate_f32_desc` | `native/include/core/scar_operator_core.h` | C/C++/CUDA | Validador fail-closed de descritor F32 `SCARFD10` (bounds + alinhamento + finitude) |
| `scar_sfield_v9_validate_e8_scar_op` | `native/include/core/scar_operator_core.h` | C/C++/CUDA | Validador fail-closed de operador `E8 + TA/TB 2-bit` `SCARFD10` |
| `scar_sfield_v9_has_any_mos_desc` | `native/include/core/scar_operator_core.h` | C/C++ | Varredura $\mathcal{O}(N_{\text{desc}})$ única de presença dos 10 descritores `MoS` em ciclos `0..M-1` |
| `scar_sfield_v9_reconcile_mos_presence` | `native/include/core/scar_operator_core.h` | C/C++/CUDA | Reconciliador fail-closed único de flag `SCAR_SFIELD_FLAG_HAS_MOS` vs descritores `MoS` (CPU/Metal/CUDA) |
| `scar_sfield_v9_reconcile_3d_presence` | `native/include/core/scar_operator_core.h` | C/C++/CUDA | Reconciliador fail-closed 1:1 único de flag `SCAR_SFIELD_FLAG_HAS_3D` vs descritores `POINT3D_*` (`memcpy` alignment-safe, preserva compat legada `rank==0`) |
| `scar_sfield_v9_validate_mos_bank` | `native/include/core/scar_operator_core.h` | C/C++/CUDA | Validador fail-closed de banco `MoS` (5 descritores) `SCARFD10` |
| `scar_sfield_v9_verify_layout_bytes` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Verificador canônico Lei 1 de `.sfield.scar v10 (SCARFD10)` (wrapper de `_ex`) |
| `scar_sfield_v9_verify_layout_bytes_ex` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Verificador granular Lei 1 (magic/CRC/disjunção/unicidade `layer_id`) |
| `scar_cpu_engine_get_config` | `native/include/core/scar_api.h` | C/C++ | Acessor TOCTOU-free da configuração carregada em `ScarCpuEngine` |
| `scar_metal_engine_get_config` | `native/include/core/scar_api.h` | C11 / ObjC++ | Acessor TOCTOU-free da configuração carregada em `ScarMetalEngine` |
| `scar_sci2d_config_validate_tolerances` | `native/include/core/scar_operator_core.h` | C/C++/CUDA | Validador fail-closed de `max_rel_err` e `abs_tolerance` |
| `scar_szr6_inspect_version` | `native/include/core/scar_codec_internal.h` | C/C++ | Discriminador único `SZR6 v1` (`<f4`) vs `SZR6 v2` (`N-D`) |
| `scar_shard_verify_mmap` | `native/include/core/scar_api.h` | C/C++/CUDA | Verificador fail-closed Lei 1 de `.scarshard` `mmap` |
| `scar_stel_pack_train_scalars16` | `native/include/core/scar_containers.h` | C/C++/CUDA | Empacotador único do schema de 16 escalares `.stel` (`SCARTEL1`) |
| `scar_stel_create_file` | `native/include/core/scar_containers.h` | C/C++/CUDA | Criador atômico de anel de telemetria `.stel` (`SCARTEL1`) |
| `scar_stel_append_frame` | `native/include/core/scar_containers.h` | C/C++/CUDA | Append lock-free de frame em anel `.stel` (`CRC32` incremental) |
| `scar_stel_read_latest` | `native/include/core/scar_containers.h` | C/C++/CUDA | Leitor fail-closed do frame mais recente de `.stel` |
| `scar_stel_verify_bytes` | `native/include/core/scar_codec_internal.h` | C/C++ | Verificador fail-closed Lei 1 de cabeçalho e payload `.stel` |
| `uscar_v2_verify_full_bytes` | `native/include/core/scar_api.h` | C/C++/CUDA | Verificador completo Lei 1 de cartuchos `.uscar v2` |
| `uscar_v2_verify_header_crc_bytes` | `native/include/core/scar_codec_internal.h` | C/C++ | Verificador único de cabeçalho 64B + `hdr_crc32` `.uscar v2` |
| `uscar_v2_compute_struct_meta_crc` | `native/include/core/scar_codec_internal.h` | C/C++ | CRC32 estrutural + validador de integridade Law-1 em $\mathcal{O}(\text{active})$ sobre invariantes de header, `dir[]`, `metas[]`, centroides E8, `self_gain`/`slot_meta_ids`, `poles_block`/`dual_poles` ativos e `slot_crc32` |
| `uscar_v2_set_top_m_buckets` | `native/include/core/scar_codec_internal.h` | C/C++ | Atualizador fail-closed Lei 1 de `hdr.top_m_buckets` em `[1, min(6, num_buckets)]` + `hdr_crc32` + `msync` |
| `scar_uscar_init_query_params` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Construtor Core único de `ScarGpuUscarQueryParams` para consulta $\mathcal{O}(1)$ `.uscar v2` (Titan Metal + PoC Metal + PoC CUDA + testes) |
| `uscar_v2_calc_slot_layout` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Calculador overflow-safe 32/64-bit único de `(pole_len, a_len, b_len, slot_len)` 64B-alinhados em `.uscar v2` (`scar_uscar_v2.c` + `scar_qw4_cuda.cu`) |
| `uscar_v2_refresh_bucket_duals` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Atualização de polos duais `2^E` por bucket em `.uscar v2` |
| `uscar_v2_build_bucket_centroids_e8` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Construtor de centroides `Gosset E8` dos buckets `.uscar v2` |
| `uscar_v2_compute_slot_crc` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Computador único de `slot_crc32` (`pole` + `A` + `B`) em `.uscar v2` |
| `uscar_v2_validate_cartridge_slot` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Validador Lei 1 de slot/CRC32 de cartucho `.uscar v2` |
| `uscar_v2_verify_or_create_for_dim` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Verificador/criador fail-closed de dimensão e permissão RW `.uscar v2` |
| `scar_seal_header64_crc32` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Selagem única fail-closed de header 64B (`payload_crc32` + `hdr_crc32` 60B + `memmove` 64B; `21×` em produção + `scar_test_common.h`/testes) |
| `SCAR_SZR6_V1_FLAG_AUTH` | `native/include/core/scar_codec_internal.h` | C/C++ | Flag `SZR6 v1` de modo autenticado |
| `SCAR_SZR6_V1_FLAG_RAW` | `native/include/core/scar_codec_internal.h` | C/C++ | Flag `SZR6 v1` de bypass raw |
| `scar_core_zarr_dtype_elem_bytes` | `native/include/core/scar_math_2e_core.inc` | All | Largura `{1,2,4,8,16}` dos 14 dtypes `SZR6 v2` |
| `SCAR_SFIELD_MAGIC_V10` | `native/include/core/scar_containers.h` | C/C++/CUDA | Magic canônico `"SCARFD10"` do container nativo puro `E8-MultiShell` (`1.250 bpw`) |
| `SCAR_SFIELD_VERSION_V10` | `native/include/core/scar_containers.h` | C/C++/CUDA | Versão canônica `10u` do container `SCARFD10` (sem caminho dual legado `v9`) |
| `SCAR_SFIELD_FLAG_KNOWN_MASK` | `native/include/core/scar_containers.h` | C/C++/CUDA | Máscara estrita Law-1 `0xFFu` de flags conhecidas em `SCARFD10` (`-8` em bits desconhecidos) |
| `SCAR_SFIELD_FLAG_MOS_DUAL_CONE` | `native/include/core/scar_containers.h` | C/C++/CUDA | Flag opt-in `0x40u` de roteamento `MoS` Dual-Cone Antitético em `.sfield.scar` (`SCARFD10`) |
| `SCAR_SFIELD_FLAG_SCACHE_MH` | `native/include/core/scar_containers.h` | C/C++/CUDA | Flag opt-in `0x80u` de `SCache` Multi-Head Block-Diagonal (`M5.14b`) em `.sfield.scar` (`SCARFD10`) |
| `scar_sfield_v9_reconcile_mh_presence` | `native/include/core/scar_operator_core.h` | C/C++/CUDA | Reconciliador fail-closed 1:1 de `SCAR_SFIELD_FLAG_SCACHE_MH` + geometria `d_bus==d_key==64*G` + `CYCLE_MEM_QKV(m)` (`M5.14b`, alignment-safe) |
| `scar_promote_and_grow_v9_ex` | `native/include/core/scar_api.h` | C/C++/CUDA | Expansão/promoção geodésica isométrica 7-eixos com `target_num_mem_stages` (`Gate Iso-MH4`, `M5.14b`) |
| `uscar_v2_compute_state_fingerprint` | `native/include/core/scar_api.h` | C/C++ | Fingerprint 64-bit ao vivo sobre `UScarHeaderV2` + diretórios de buckets + metas (muda em todo wipe GDPR `0x00`/mint) |
| `uscar_v2_create_file_excl` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Criação atômica exclusiva (`O_EXCL`) de `.uscar v2` sem clobber `rename()` (`scar_uscar_v2.c` + `test_c99_phase0.c` + overlay `scar_b2b`) |
| `SCAR_USCAR_HDR_DIR_OFFSET_BYTE` | `native/include/core/scar_math_2e_core.inc` | All | Offset ABI `40u` de `UScarHeaderV2::dir_offset` verificado por `offsetof` em `scar_api.h` |
| `SCAR_USCAR_HDR_META_OFFSET_BYTE` | `native/include/core/scar_math_2e_core.inc` | All | Offset ABI `48u` de `UScarHeaderV2::meta_offset` verificado por `offsetof` em `scar_api.h` |
| `SCAR_USCAR_FLAG_WIPED_0X00` | `native/include/core/scar_math_2e_core.inc` | All | Flag `0x80u` de cartucho apagado GDPR `0x00` verificado em `scar_api.h` |
| `SCAR_USCAR_SROT_CAP` | `native/include/core/scar_math_2e_core.inc` | All | Capacidade canônica `4096u` do scratch rotacionado `.uscar v2` |
| `scar_write_buffer_atomic_excl` | `native/include/core/scar_codec_internal.h` | `C11/C++20` | Escrita atômica `O_EXCL` + `link(tmp, dst)` exclusivo com `(st_dev, st_ino)` pré-publicação |
| `scar_hash_bytes_fnv1a64` | `native/include/core/scar_codec_internal.h` | C/C++ | Hash FNV-1a 64-bit + `scar_core_splitmix64` |
| `scar_hash_bytes_fnv1a64_triple` | `native/include/core/scar_codec_internal.h` | C/C++ | Hash FNV-1a 64-bit 3-buffers `a \|\| b \|\| c` zero-copy |
| `scar_find_bytes` | `native/include/core/scar_codec_internal.h` | C/C++ | Busca de subsequência de bytes limitada por comprimento (NUL-safe, zero `strstr`/`strlen`) |
| `scar_core_qmc_iso_unit_rms_f32` | `native/include/core/scar_math_2e_core.inc` | All | Coordenada Zero-Gaussiana isotrópica `[-sqrt(3), +sqrt(3)]` de RMS unitário via `SplitMix64` |
| `SCAR_ALIGN32` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Macro portátil de alinhamento 32B (`_Alignas(32)`/`alignas(32)`) para buffers SIMD `D4 VQ4` |
| `SCAR_ALIGN64` | `native/include/core/scar_containers.h` | C/C++/CUDA | Alinhamento `size_t` a 64 bytes |
| `SCAR_ALIGN64_U64` | `native/include/core/scar_containers.h` | C/C++/CUDA | Alinhamento `uint64_t` a 64 bytes |
| `scar_align64_uptr` | `native/include/core/scar_containers.h` | C/C++/CUDA | Alinhamento `uintptr_t` a 64 bytes (arenas host/GPU) |
| `scar_make_tmp_path` | `native/include/core/scar_containers.h` | C/C++/CUDA | Composição segura de caminho temporário com checagem de truncamento |
| `scar_fmt_tmp_path` | `native/include/core/scar_containers.h` | C/C++/CUDA | Formatação `printf`-checked de caminho temporário seguro |
| `scar_checked_mul_sz` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Multiplicação `size_t` *overflow-safe* |
| `scar_checked_mul3_sz` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Multiplicação tripla `a * b * c` em `size_t` *overflow-safe* |
| `scar_checked_add_sz` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Adição `size_t` *overflow-safe* |
| `scar_checked_add_u64` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Adição `uint64_t` *overflow-safe* |
| `scar_checked_mul_u64` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Multiplicação `uint64_t` *overflow-safe* (`SCARQW41`, `SCARENG1`, `safetensors`) |
| `scar_checked_mul3_u64` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Multiplicação tripla `a * b * c` em `uint64_t` *overflow-safe* |
| `scar_u64_fits_size_t` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Predicado Law-6 (`#if SIZE_MAX < UINT64_MAX`, zero `-Werror=type-limits` no GCC 64-bit) |
| `scar_range_in_bounds_u64` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Verificação *overflow-safe* `[off, off + len) <= total` em `uint64_t` |
| `scar_checked_add_align64` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Acumulação 64B-alinhada *overflow-safe* |
| `scar_checked_align_pow2_sz` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Alinhamento `size_t` para potência de 2 *overflow-safe* (`4B`, `64B`, etc.) |
| `scar_scratch_arena_init` | `native/include/core/scar_api.h` | C/C++ | Inicializador 64B-alinhado de `ScarScratchArena` (0-malloc steady-state) |
| `scar_scratch_arena_alloc64` | `native/include/core/scar_api.h` | C/C++ | Alocador bump 64B-alinhado em `ScarScratchArena` |
| `scar_scratch_arena_free` | `native/include/core/scar_api.h` | C/C++ | Liberação segura de `ScarScratchArena` |
| `scar_arena_has_room` | `native/include/core/scar_codec_internal.h` | C/C++ | Verificação *overflow-safe* de folga em `ScarScratchArena` |
| `scar_aligned_alloc64` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Alocação heap 64B-alinhada única (`posix_memalign` centralizado) |
| `scar_aligned_alloc_page` | `native/include/core/scar_codec_internal.h` | C/C++ | Alocação heap alinhada a página OS (`sysconf(_SC_PAGESIZE)`, fallback `4096B`; `Zero-Copy` Apple Metal / POSIX) |
| `scar_cmp_f64_asc` | `native/include/core/scar_codec_internal.h` | C/C++ | Comparador `qsort` ascendente `double` (imune a subtração overflow) |
| `scar_ld_u16` | `native/include/core/scar_codec_internal.h` | C/C++ | Leitura alinhamento-segura `uint16_t` via `memcpy` (Lei 8) |
| `scar_ld_i16` | `native/include/core/scar_codec_internal.h` | C/C++ | Leitura alinhamento-segura `int16_t` via `memcpy` (Lei 8) |
| `scar_ld_u32` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Leitura alinhamento-segura `uint32_t` via `memcpy` (Lei 8) |
| `scar_ld_u64` | `native/include/core/scar_codec_internal.h` | C/C++ | Leitura alinhamento-segura `uint64_t` via `memcpy` (Lei 8) |
| `scar_ld_f32` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Leitura alinhamento-segura `float` via `memcpy` (Lei 8) |
| `scar_st_u16` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Escrita alinhamento-segura `uint16_t` via `memcpy` (Lei 8) |
| `scar_st_u32` | `native/include/core/scar_codec_internal.h` | C/C++ | Escrita alinhamento-segura `uint32_t` via `memcpy` (Lei 8) |
| `scar_st_u64` | `native/include/core/scar_codec_internal.h` | C/C++ | Escrita alinhamento-segura `uint64_t` via `memcpy` (Lei 8) |
| `scar_st_f32` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Escrita alinhamento-segura `float` via `memcpy` (Lei 8) |
| `scar_ld_be16` | `native/include/core/scar_codec_internal.h` | C/C++ | Leitura big-endian `uint16_t` (FITS/NetCDF/Zarr/NPY) |
| `scar_ld_be_i16` | `native/include/core/scar_codec_internal.h` | C/C++ | Leitura big-endian `int16_t` via `memcpy` (FITS/NetCDF/NPY) |
| `scar_ld_be32` | `native/include/core/scar_codec_internal.h` | C/C++ | Leitura big-endian `uint32_t` |
| `scar_ld_be_i32` | `native/include/core/scar_codec_internal.h` | C/C++ | Leitura big-endian `int32_t` via `memcpy` (FITS/NetCDF/NPY) |
| `scar_ld_be64` | `native/include/core/scar_codec_internal.h` | C/C++ | Leitura big-endian `uint64_t` |
| `scar_ld_be_i64` | `native/include/core/scar_codec_internal.h` | C/C++ | Leitura big-endian `int64_t` via `memcpy` (NPY) |
| `scar_ld_le16` | `native/include/core/scar_codec_internal.h` | C/C++ | Leitura explicitamente little-endian `uint16_t` (GZIP/ZIP/WFDB/Zarr/NPY) |
| `scar_ld_le_i16` | `native/include/core/scar_codec_internal.h` | C/C++ | Leitura explicitamente little-endian `int16_t` (EDF/Zarr/NPY) |
| `scar_ld_le32` | `native/include/core/scar_codec_internal.h` | C/C++ | Leitura explicitamente little-endian `uint32_t` (GZIP/ZIP/Zarr/NPY) |
| `scar_ld_le_i32` | `native/include/core/scar_codec_internal.h` | C/C++ | Leitura explicitamente little-endian `int32_t` via `memcpy` (Zarr v3/NPY) |
| `scar_ld_le64` | `native/include/core/scar_codec_internal.h` | C/C++ | Leitura explicitamente little-endian `uint64_t` (Zarr v3/NPY) |
| `scar_ld_le_i64` | `native/include/core/scar_codec_internal.h` | C/C++ | Leitura explicitamente little-endian `int64_t` via `memcpy` (Zarr v3/NPY) |
| `scar_st_be32` | `native/include/core/scar_codec_internal.h` | C/C++ | Escrita big-endian `uint32_t` (PNG/SHA-256/NetCDF-3/FITS) |
| `scar_st_le16` | `native/include/core/scar_codec_internal.h` | C/C++ | Escrita explicitamente little-endian `uint16_t` (DEFLATE/NPY/ZIP) |
| `scar_st_le32` | `native/include/core/scar_codec_internal.h` | C/C++ | Escrita explicitamente little-endian `uint32_t` (`SCARQW4C` + `scar-qw4-convert`) |
| `scar_pack_f32_to_le16_finite_bytes` | `native/include/core/scar_codec_internal.h` | C/C++ | Conversão `float[] -> uint16_t[]` IEEE-754 FP16 finito little-endian (`NaN -> +0.0`, `±Inf -> ±65504`; `scar-qw4-convert`) |
| `scar_pack_f32_to_le32_sanitized_bytes` | `native/include/core/scar_codec_internal.h` | C/C++ | Conversão `float[] -> uint32_t[]` IEEE-754 FP32 sanitizado little-endian (`NaN -> +0.0`, `±Inf -> ±FLT_MAX`; `scar-qw4-convert`) |
| `scar_cli_check_output_regular_or_enoent` | `native/include/core/scar_codec_internal.h` | C/C++ | Guarda Law-10 pré-trabalho exigindo destino `S_ISREG` existente ou `lstat + errno == ENOENT` (`scar-qw4-convert` + `scar-qw4-infer`) |
| `scar_byte_ranges_overlap` | `native/include/core/scar_containers.h` | C/C++/CUDA | Verificador *overflow-safe* de sobreposição de faixas de memória para guardas de aliasing |
| `scar_write_all_fd` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Escrita completa `EINTR`-safe sobre descritor POSIX |
| `scar_open_regular_fd` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Abertura segura de arquivo regular (`S_ISREG` + rejeição de FIFO/dir) |
| `scar_fopen_regular_ro` | `native/include/core/scar_codec_internal.h` | C/C++ | Abertura segura `FILE*` somente-leitura (`S_ISREG` + rejeição de FIFO/dir) |
| `scar_file_is_absent_enoent` | `native/include/core/scar_codec_internal.h` | C/C++ | Predicado Lei 10 `lstat(path) != 0 && errno == ENOENT` (jamais engole `EACCES`/`ELOOP`/FIFO/symlink) |
| `scar_paths_may_alias` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Anti-aliasing POSIX 128-saltos + `lstat` fail-closed |
| `scar_path_in_dir_may_alias` | `native/include/core/scar_codec_internal.h` | C/C++ | Anti-aliasing fail-closed impedindo escrita sobre diretório ou qualquer arquivo dentro de `dir_path` |
| `scar_open_unique_tmp_fd` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Abertura exclusiva `O_CREAT \| O_EXCL` (zero `O_TRUNC`) |
| `scar_write_buffer_atomic` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Escrita atômica `O_EXCL + fsync + rename` de buffer |
| `scar_copy_file_atomic` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Cópia atômica `O_EXCL + fsync + rename` (snapshot `.best.uscar`) |
| `scar_atomic_file_open` | `native/include/core/scar_codec_internal.h` | C/C++ | Stream `FILE*` atômico (`O_EXCL`, zero write-`fopen`) |
| `scar_atomic_file_commit` | `native/include/core/scar_codec_internal.h` | C/C++ | Commit `fflush + fsync + fclose + rename` com rollback automático |
| `scar_atomic_file_abort` | `native/include/core/scar_codec_internal.h` | C/C++ | Rollback `fclose + unlink` de `ScarAtomicFile` |
| `scar_monotonic_seconds` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Relógio monotônico único (`CLOCK_MONOTONIC`, segundos) |
| `scar_monotonic_ms` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Relógio monotônico único (milissegundos) |
| `scar_grow_trigger_str` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Rótulo curto/detalhado de `SCAR_GROW_TRIGGER_*` |
| `scar_cli_check_path_aliasing` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Matriz fail-closed de anti-aliasing outputs × inputs em CLIs |
| `scar_unpack_le16_to_f32` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Desempacotador LE16 FP16 -> FP32 simétrico a `scar_pack_f32_to_le16_finite_bytes` |
| `scar_unpack_le16_to_f32_sanitized` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Desempacotador LE16 FP16 -> FP32 finito via `scar_core_f16_bits_to_f32_finite` (`NaN`/`±Inf` -> `0.0f`, paridade CPU + Metal + CUDA) |
| `scar_cli_parse_f32_nonneg` | `native/include/core/scar_cli_args.h` | C/C++/CUDA | Parser fail-closed de `float >= 0` (rejeita `NaN`/`Inf`/`0x`/`-0.0`) |
| `scar_cli_parse_f32_bounded` | `native/include/core/scar_cli_args.h` | C/C++/CUDA | Parser fail-closed de `float` em `[min_v, max_v]` (inclusive `min_v < 0`) |
| `scar_cli_parse_u32_bounded` | `native/include/core/scar_cli_args.h` | C/C++/CUDA | Parser fail-closed de `uint32_t` em `[min_v, max_v]` |
| `scar_cli_parse_u64_bounded` | `native/include/core/scar_cli_args.h` | C/C++/CUDA | Parser fail-closed de `uint64_t` em `[min_v, max_v]` |
| `scar_cli_parse_u32_mult64` | `native/include/core/scar_cli_args.h` | C/C++/CUDA | Parser fail-closed de múltiplo exato de 64 em `[64, 65472]` |
| `scar_cli_is_help_arg` | `native/include/core/scar_cli_args.h` | C/C++/CUDA | Predicado único de flag `--help` / `-h` em loop de opções (nunca sequestra valores literais) |
| `scar_cli_is_flag_or_help_arg` | `native/include/core/scar_cli_args.h` | C/C++/CUDA | Predicado de rejeição de flags (`-h`/`--help`/`--*`) e strings vazias em caminhos/posicionais |
| `scar_cli_parse_path_arg` | `native/include/core/scar_cli_args.h` | C/C++/CUDA | Parser Lei 10 de argumento de caminho de arquivo (impede sequestro de flags como filename) |
| `scar_cosine_similarity_f32_f64` | `native/include/core/scar_cli_args.h` | C/C++/CUDA | Cosseno FP64 fail-closed (`NaN`/`Inf` -> `0.0`, subnormal-safe `1e-300`) |
| `scar_auto_grow_resolve_plan` | `native/include/core/scar_operator_core.h` | C/C++/CUDA | Planejador único `Lean -> Titan` (7 eixos, CPU/CUDA) |
| `scar_auto_grow_tracker_update` | `native/include/core/scar_operator_core.h` | C/C++/CUDA | Rastreador único EMA de gatilhos `VORONOI_STALL` / `CAP_PLATEAU` |
| `SCAR_PARALLEL_MAX_WORKERS` | `native/include/core/scar_operator_core.h` | C/C++ | Teto canônico `16u` de workers do despachante multi-core `scar_parallel_chunks_run` |
| `ScarParallelChunkFn` | `native/include/core/scar_operator_core.h` | C/C++ | Callback de trabalho por chunk do despachante multi-core soberano |
| `scar_parallel_chunks_run` | `native/include/core/scar_operator_core.h` | C/C++ | Despachante multi-core reentrante (`Apple GCD` / `POSIX pthreads`, `SCAR_NUM_THREADS`, `0` malloc) |
| `scar_parallel_set_max_threads` | `native/include/core/scar_operator_core.h` | C/C++ | Controle atômico programático de limite de threads (`1..16`, `0 = auto/env`) |
| `scar_parallel_get_max_threads` | `native/include/core/scar_operator_core.h` | C/C++ | Leitor atômico de concorrência efetiva (override -> `SCAR_NUM_THREADS` -> CPUs online) |
| `SCAR_TEST_CHECK_TRUE` | `native/tests/core/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Macro padrão fail-closed de asserção em suítes nativas |
| `scar_test_now_ms` | `native/tests/core/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Wrapper monotônico em ms para testes |
| `scar_test_fmax_nan_prop_f64` | `native/tests/core/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Máximo `FP64` propagador de `NaN`/`Inf` (jamais engole `NaN` como `fmax`/`if (v > m)`) |
| `scar_test_fmax_nan_prop_f32` | `native/tests/core/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Máximo `FP32` propagador de `NaN`/`Inf` (jamais engole `NaN` como `fmaxf`/`if (v > m)`) |
| `scar_test_err_within_f64` | `native/tests/core/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Predicado `NaN`-safe `scar_isfinite_f64(val) && scar_isfinite_f64(tol) && val <= tol` |
| `scar_test_find_cli_bin` | `native/tests/core/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Resolvedor único `access(X_OK)` de binários CLI em `build/`, `build_san/` e CMake |
| `scar_test_cli_rejected_cleanly` | `native/tests/core/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Predicado `WIFEXITED && 0 < WEXITSTATUS < 126` para rejeição CLI sem crash/127 |
| `scar_test_v1_delta_mode` | `native/tests/core/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Seletor fail-closed `SCAR_TEST_V1_DELTA=1` (estritamente sob `SCAR_ENABLE_V1==1` compile+runtime; `-1` em `V1=0` ou inválido) |
| `scar_test_cos_f32` | `native/tests/core/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Cosseno FP32 delegando a `scar_cosine_similarity_f32_f64` |
| `scar_test_v9_has_lid` | `native/tests/core/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Predicado de presença de `layer_id` delegando a `scar_sfield_v9_find_desc` |
| `scar_test_reseal_v9_hdr_payload_only` | `native/tests/core/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Resselo de `payload_crc32` + `hdr_crc32` em `.sfield.scar v10 (SCARFD10)` (preserva `tensor_crc32`) |
| `scar_test_reseal_v9_crcs` | `native/tests/core/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Resselo bounds-checked + alignment-safe de CRCs `.sfield.scar v10 (SCARFD10)` |
| `scar_test_reseal_v6_crcs` | `native/tests/core/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Resselo único de `payload_crc32` + `hdr_crc32` em `.scar v6` |
| `scar_test_reseal_uscar_v2_crcs` | `native/tests/core/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Resselo único de `payload_crc32` + `hdr_crc32` em `.uscar v2` |
| `scar_test_all_finite_f32` | `native/tests/core/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Verificação de finitude de array `float32` em testes |
| `scar_test_cos_strict_f64` | `native/tests/core/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Cosseno estrito de paridade (rejeita `NaN`/`Inf` com `-1.0`) |
| `scar_test_check_2bit_ternary` | `native/tests/core/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Wrapper de teste sobre `scar_ternary_matrix_validate_2bit` |
| `scar_test_build_m56_oblique_basis` | `native/tests/core/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Construtor determinístico da base oblíqua `U_J`/`U_tilde_J` para testes `Behrens–Scharf` |
| `scar_test_fill_m56_oblique_frames` | `native/tests/core/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Gerador determinístico de quadros `in_d_by_t` para testes `Behrens–Scharf` |
| `scar_test_fill_p4_nd_cube_and_spikes` | `native/tests/core/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Gerador determinístico de volume 3D `SCARNDv1` + 4 spikes adversariais |
| `scar_test_fill_p5_sci2d_adversarial_field` | `native/tests/core/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Gerador determinístico adversarial `SC2DSCAR v2` (18-décadas `1e-12/1e+6`, `G0`, `-0.0f`, `sNaN`, `±Inf`, subnormal) |
| `scar_test_write_npy_file` | `native/tests/core/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Escritor atômico `.npy` v1/v2/v3 único para testes adversariais |
| `scar_test_write_npy_f32` | `native/tests/core/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Escritor atômico `.npy` `<f4` (Law 7 `sNaN`-safe via `scar_ld_u32`) para testes CLI |
| `scar_resolve_tmpdir` | `native/include/core/scar_containers.h` | C/C++ | Resolvedor canônico de diretório temporário (`SCAR_TEST_TMPDIR -> /tmp -> TMPDIR -> build/test_tmp`) |
| `scar_st_le64` | `native/include/core/scar_codec_internal.h` | C/C++ | Escrita little-endian alignment-safe `uint64_t` |
| `scar_checked_align_pow2_u64` | `native/include/core/scar_codec_internal.h` | C/C++ | Alinhamento `uint64_t` potência de 2 *overflow-safe* |
| `scar_dst_path_reject_nonreg` | `native/include/core/scar_codec_internal.h` | C/C++ | Guarda Law-10 `lstat(!S_ISREG \|\| errno != ENOENT)` fail-closed contra symlinks/diretórios/FIFOs/`ELOOP`/`EACCES` antes de escrita atômica (`scar_container.c` + `scar_operator_core.c` + `scar_qw4_containers.c` 4×) |
| `scar_open_regular_nofollow_at_fd` | `native/include/core/scar_codec_internal.h` | C/C++ | Abertura segura `fstatat(S_ISREG)` + `openat(O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC)` + `fstat(dev/ino)` + `st_nlink==1` opcional |
| `scar_open_regular_nofollow_fd` | `native/include/core/scar_codec_internal.h` | C/C++ | Wrapper `AT_FDCWD` sobre `scar_open_regular_nofollow_at_fd` |
| `SCAR_POSIX_IO_MAX_CHUNK` | `native/include/core/scar_codec_internal.h` | C/C++ | Teto único `256 MiB` por syscall `read`/`pread`/`write` prevenindo `EINVAL` Darwin `>= 2 GiB` |
| `scar_read_exact_fd` | `native/include/core/scar_codec_internal.h` | C/C++ | Leitor exato EINTR-safe em descritor POSIX em fatias `SCAR_POSIX_IO_MAX_CHUNK` |
| `scar_pread_exact_fd` | `native/include/core/scar_codec_internal.h` | C/C++ | Leitor `pread()` exato `EINTR`/short-read/EOF fail-closed com guardas `scar_range_in_bounds_u64` & `INT64_MAX` |
| `scar_fd_enable_direct_nocache` | `native/include/core/scar_codec_internal.h` | C/C++ | Configurador único `F_RDAHEAD=0` + `F_NOCACHE=1` anti-poluição UBC |
| `scar_verify_eof_fd` | `native/include/core/scar_codec_internal.h` | C/C++ | Sonda EOF EINTR-safe contra crescimento concorrente de arquivo |
| `scar_read_regular_file_bounded_ex` | `native/include/core/scar_codec_internal.h` | C/C++ | Leitor bounds-checked `[min, max]` + `scar_verify_eof_fd` + NUL-terminado (`nofollow=1` estrito / `nofollow=0` HF Hub snapshots) |
| `scar_read_regular_file_bounded` | `native/include/core/scar_codec_internal.h` | C/C++ | Wrapper `nofollow=1` (`O_NOFOLLOW`) sobre `scar_read_regular_file_bounded_ex` |
| `scar_secure_zero_mem` | `native/include/core/scar_codec_internal.h` | C/C++/CUDA | Zeroização `volatile uint8_t*` anti-DSE |
| `SCAR_NOINLINE` | `native/include/core/scar_codec_internal.h` | C/C++ | Atributo portátil `noinline` para isolar frames grandes de caminhos frios fora do prólogo do hot path |
| `scar_runtime_v1_enabled` | `native/include/core/scar_api.h` | C/C++ | Consulta ABI de runtime `0/1` sobre se `libscar_core` foi compilada com `SCAR_ENABLE_V1=1` |

### Estado 2 — Uso Único em Header/Shader Compartilhado (`<= 1` consumidor ativo)

| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `scar_titan_cuda_engine_get_uscar_caps` | `native/include/core/scar_api.h` | Já na C ABI pública (`scar_api.h` / overlay `scar_b2b`; consulta TOCTOU-free de `num_buckets`/`max_leaf_cap` do `.uscar v2` mapeado) |
| `SCAR_ZND_FLAG_KNOWN_MASK` | `native/include/core/scar_math_2e_core.inc` | Máscara `0x007Fu` de validação `SZR6 v2`; `1×` em `scar_scientific_nd_zarr.c` |
| `scar_titan_cuda_engine_get_config` | `native/include/core/scar_api.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_titan_cuda_set_exec_thresholds` | `native/include/core/scar_api.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_titan_cuda_set_cycle_chunk_pulses` | `native/include/core/scar_api.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_titan_cuda_set_fast_1slice` | `native/include/core/scar_api.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_titan_cuda_estimate_train_arena_bytes` | `native/include/core/scar_api.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_hash_bytes_fnv1a32_nonzero` | `native/include/core/scar_codec_internal.h` | Hash FNV-1a 32-bit `0 -> 1u` para tags `ArtifactRing`, `1×` em `qw4_extract_artifact_path_tag` |
| `scar_canonical_eval_print_summary` | `native/include/core/scar_codec_internal.h` | Overlay `scar_b2b` |
| `scar_cli_parse_f64_nonneg` | `native/include/core/scar_cli_args.h` | `1×` em `scar_cli.c` via `cli_parse_common_sci_flag` |
| `scar_test_fill_m56_decode_matrix` | `native/tests/core/scar_test_common.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_test_fill_p4_szr6_dtype_buf` | `native/tests/core/scar_test_common.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_test_fill_p5_compressible_lossless_field` | `native/tests/core/scar_test_common.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_test_fill_p5_subnormal_3d_cube` | `native/tests/core/scar_test_common.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_cli_parse_i32_bounded` | `native/include/core/scar_cli_args.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_test_fill_m56_quant_blocks16` | `native/tests/core/scar_test_common.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |

### Estado 3 — Dívida DRY Aberta

- **0 itens.**
