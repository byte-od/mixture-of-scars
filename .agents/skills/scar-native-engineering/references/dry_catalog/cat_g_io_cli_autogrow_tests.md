# Categoria G — I/O Atômico `O_EXCL`, Alinhamento `64B`, Overflow-Safe, `scar_cli_args.h` & Testes

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `G`** · **`158` Estado 1 + `9` Estado 2 = `167` símbolos (`0` Estado 3)**

## Categoria G — I/O Atômico `O_EXCL`, Alinhamento `64B`, Overflow-Safe, `scar_cli_args.h` & Testes

### Estado 1 — Canônico Compartilhado (Reuso Obrigatório, Zero Bypass)
| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `SCAR_ALIGN32` | `native/include/scar_codec_internal.h` | C/C++/CUDA | Macro portátil de alinhamento 32B (`_Alignas(32)`/`alignas(32)`) para buffers SIMD `D4 VQ4` |
| `SCAR_ALIGN64` | `native/include/scar_containers.h` | C/C++/CUDA | Alinhamento `size_t` a 64 bytes |
| `SCAR_ALIGN64_U64` | `native/include/scar_containers.h` | C/C++/CUDA | Alinhamento `uint64_t` a 64 bytes |
| `scar_align64_uptr` | `native/include/scar_containers.h` | C/C++/CUDA | Alinhamento `uintptr_t` a 64 bytes (arenas host/GPU) |
| `scar_make_tmp_path` | `native/include/scar_containers.h` | C/C++/CUDA | Composição segura de caminho temporário com checagem de truncamento |
| `scar_fmt_tmp_path` | `native/include/scar_containers.h` | C/C++/CUDA | Formatação `printf`-checked de caminho temporário seguro |
| `scar_checked_mul_sz` | `native/include/scar_codec_internal.h` | C/C++/CUDA | Multiplicação `size_t` *overflow-safe* |
| `scar_checked_mul3_sz` | `native/include/scar_codec_internal.h` | C/C++/CUDA | Multiplicação tripla `a * b * c` em `size_t` *overflow-safe* |
| `scar_checked_add_sz` | `native/include/scar_codec_internal.h` | C/C++/CUDA | Adição `size_t` *overflow-safe* |
| `scar_checked_add_u64` | `native/include/scar_codec_internal.h` | C/C++/CUDA | Adição `uint64_t` *overflow-safe* |
| `scar_checked_mul_u64` | `native/include/scar_codec_internal.h` | C/C++/CUDA | Multiplicação `uint64_t` *overflow-safe* (`SCARQW41`, `SCARENG1`, `safetensors`) |
| `scar_checked_mul3_u64` | `native/include/scar_codec_internal.h` | C/C++/CUDA | Multiplicação tripla `a * b * c` em `uint64_t` *overflow-safe* |
| `scar_u64_fits_size_t` | `native/include/scar_codec_internal.h` | C/C++/CUDA | Predicado Law-6 (`#if SIZE_MAX < UINT64_MAX`, zero `-Werror=type-limits` no GCC 64-bit) |
| `scar_range_in_bounds_u64` | `native/include/scar_codec_internal.h` | C/C++/CUDA | Verificação *overflow-safe* `[off, off + len) <= total` em `uint64_t` |
| `scar_checked_add_align64` | `native/include/scar_codec_internal.h` | C/C++/CUDA | Acumulação 64B-alinhada *overflow-safe* |
| `scar_checked_align_pow2_sz` | `native/include/scar_codec_internal.h` | C/C++/CUDA | Alinhamento `size_t` para potência de 2 *overflow-safe* (`4B`, `64B`, etc.) |
| `scar_scratch_arena_init` | `native/include/scar_api.h` | C/C++ | Inicializador 64B-alinhado de `ScarScratchArena` (0-malloc steady-state) |
| `scar_scratch_arena_alloc64` | `native/include/scar_api.h` | C/C++ | Alocador bump 64B-alinhado em `ScarScratchArena` |
| `scar_scratch_arena_free` | `native/include/scar_api.h` | C/C++ | Liberação segura de `ScarScratchArena` |
| `scar_arena_init_heap` | `native/include/scar_scientific_codec.h` | C/C++ | Wrapper público científico de inicialização heap de `ScarScratchArena` |
| `scar_arena_destroy` | `native/include/scar_scientific_codec.h` | C/C++ | Wrapper público científico de liberação de `ScarScratchArena` |
| `scar_arena_alloc64` | `native/include/scar_scientific_codec.h` | C/C++ | Wrapper público científico de alocação bump 64B em `ScarScratchArena` |
| `scar_arena_mark` | `native/include/scar_scientific_codec.h` | C/C++ | Checkpoint de topo de `ScarScratchArena` (escopos aninhados 0-malloc) |
| `scar_arena_reset` | `native/include/scar_scientific_codec.h` | C/C++ | Restauração de topo de `ScarScratchArena` para marca anterior |
| `scar_arena_has_room` | `native/include/scar_codec_internal.h` | C/C++ | Verificação *overflow-safe* de folga em `ScarScratchArena` |
| `scar_aligned_alloc64` | `native/include/scar_codec_internal.h` | C/C++/CUDA | Alocação heap 64B-alinhada única (`posix_memalign` centralizado) |
| `scar_aligned_alloc_page` | `native/include/scar_codec_internal.h` | C/C++ | Alocação heap alinhada a página OS (`sysconf(_SC_PAGESIZE)`, fallback `4096B`; `Zero-Copy` Apple Metal / POSIX) |
| `scar_cmp_f64_asc` | `native/include/scar_codec_internal.h` | C/C++ | Comparador `qsort` ascendente `double` (imune a subtração overflow) |
| `scar_ld_u16` | `native/include/scar_codec_internal.h` | C/C++ | Leitura alinhamento-segura `uint16_t` via `memcpy` (Lei 8) |
| `scar_ld_i16` | `native/include/scar_codec_internal.h` | C/C++ | Leitura alinhamento-segura `int16_t` via `memcpy` (Lei 8) |
| `scar_ld_u32` | `native/include/scar_codec_internal.h` | C/C++/CUDA | Leitura alinhamento-segura `uint32_t` via `memcpy` (Lei 8) |
| `scar_ld_u64` | `native/include/scar_codec_internal.h` | C/C++ | Leitura alinhamento-segura `uint64_t` via `memcpy` (Lei 8) |
| `scar_ld_f32` | `native/include/scar_codec_internal.h` | C/C++/CUDA | Leitura alinhamento-segura `float` via `memcpy` (Lei 8) |
| `scar_st_u16` | `native/include/scar_codec_internal.h` | C/C++/CUDA | Escrita alinhamento-segura `uint16_t` via `memcpy` (Lei 8) |
| `scar_st_u32` | `native/include/scar_codec_internal.h` | C/C++ | Escrita alinhamento-segura `uint32_t` via `memcpy` (Lei 8) |
| `scar_st_u64` | `native/include/scar_codec_internal.h` | C/C++ | Escrita alinhamento-segura `uint64_t` via `memcpy` (Lei 8) |
| `scar_st_f32` | `native/include/scar_codec_internal.h` | C/C++/CUDA | Escrita alinhamento-segura `float` via `memcpy` (Lei 8) |
| `scar_ld_be16` | `native/include/scar_codec_internal.h` | C/C++ | Leitura big-endian `uint16_t` (FITS/NetCDF/Zarr/NPY) |
| `scar_ld_be_i16` | `native/include/scar_codec_internal.h` | C/C++ | Leitura big-endian `int16_t` via `memcpy` (FITS/NetCDF/NPY) |
| `scar_ld_be32` | `native/include/scar_codec_internal.h` | C/C++ | Leitura big-endian `uint32_t` |
| `scar_ld_be_i32` | `native/include/scar_codec_internal.h` | C/C++ | Leitura big-endian `int32_t` via `memcpy` (FITS/NetCDF/NPY) |
| `scar_ld_be64` | `native/include/scar_codec_internal.h` | C/C++ | Leitura big-endian `uint64_t` |
| `scar_ld_be_i64` | `native/include/scar_codec_internal.h` | C/C++ | Leitura big-endian `int64_t` via `memcpy` (NPY) |
| `scar_ld_le16` | `native/include/scar_codec_internal.h` | C/C++ | Leitura explicitamente little-endian `uint16_t` (GZIP/ZIP/WFDB/Zarr/NPY) |
| `scar_ld_le_i16` | `native/include/scar_codec_internal.h` | C/C++ | Leitura explicitamente little-endian `int16_t` (EDF/Zarr/NPY) |
| `scar_ld_le32` | `native/include/scar_codec_internal.h` | C/C++ | Leitura explicitamente little-endian `uint32_t` (GZIP/ZIP/Zarr/NPY) |
| `scar_ld_le_i32` | `native/include/scar_codec_internal.h` | C/C++ | Leitura explicitamente little-endian `int32_t` via `memcpy` (Zarr v3/NPY) |
| `scar_ld_le64` | `native/include/scar_codec_internal.h` | C/C++ | Leitura explicitamente little-endian `uint64_t` (Zarr v3/NPY) |
| `scar_ld_le_i64` | `native/include/scar_codec_internal.h` | C/C++ | Leitura explicitamente little-endian `int64_t` via `memcpy` (Zarr v3/NPY) |
| `scar_st_be32` | `native/include/scar_codec_internal.h` | C/C++ | Escrita big-endian `uint32_t` (PNG/SHA-256/NetCDF-3/FITS) |
| `scar_st_le16` | `native/include/scar_codec_internal.h` | C/C++ | Escrita explicitamente little-endian `uint16_t` (DEFLATE/NPY/ZIP) |
| `scar_st_le32` | `native/include/scar_codec_internal.h` | C/C++ | Escrita explicitamente little-endian `uint32_t` (`SCARQW4C` + `scar-qw4-convert`) |
| `scar_pack_f32_to_le16_finite_bytes` | `native/include/scar_codec_internal.h` | C/C++ | Conversão `float[] -> uint16_t[]` IEEE-754 FP16 finito little-endian (`NaN -> +0.0`, `±Inf -> ±65504`; `scar-qw4-convert`) |
| `scar_pack_f32_to_le32_sanitized_bytes` | `native/include/scar_codec_internal.h` | C/C++ | Conversão `float[] -> uint32_t[]` IEEE-754 FP32 sanitizado little-endian (`NaN -> +0.0`, `±Inf -> ±FLT_MAX`; `scar-qw4-convert`) |
| `scar_cli_check_output_regular_or_enoent` | `native/include/scar_codec_internal.h` | C/C++ | Guarda Law-10 pré-trabalho exigindo destino `S_ISREG` existente ou `lstat + errno == ENOENT` (`scar-qw4-convert` + `scar-qw4-infer`) |
| `scar_byte_ranges_overlap` | `native/include/scar_containers.h` | C/C++/CUDA | Verificador *overflow-safe* de sobreposição de faixas de memória para guardas de aliasing |
| `scar_write_all_fd` | `native/include/scar_codec_internal.h` | C/C++/CUDA | Escrita completa `EINTR`-safe sobre descritor POSIX |
| `scar_open_regular_fd` | `native/include/scar_codec_internal.h` | C/C++/CUDA | Abertura segura de arquivo regular (`S_ISREG` + rejeição de FIFO/dir) |
| `scar_fopen_regular_ro` | `native/include/scar_codec_internal.h` | C/C++ | Abertura segura `FILE*` somente-leitura (`S_ISREG` + rejeição de FIFO/dir) |
| `scar_file_is_absent_enoent` | `native/include/scar_codec_internal.h` | C/C++ | Predicado Lei 10 `lstat(path) != 0 && errno == ENOENT` (jamais engole `EACCES`/`ELOOP`/FIFO/symlink) |
| `scar_paths_may_alias` | `native/include/scar_codec_internal.h` | C/C++/CUDA | Anti-aliasing POSIX 128-saltos + `lstat` fail-closed |
| `scar_path_in_dir_may_alias` | `native/include/scar_codec_internal.h` | C/C++ | Anti-aliasing fail-closed impedindo escrita sobre diretório ou qualquer arquivo dentro de `dir_path` |
| `scar_open_unique_tmp_fd` | `native/include/scar_codec_internal.h` | C/C++/CUDA | Abertura exclusiva `O_CREAT \| O_EXCL` (zero `O_TRUNC`) |
| `scar_write_buffer_atomic` | `native/include/scar_codec_internal.h` | C/C++/CUDA | Escrita atômica `O_EXCL + fsync + rename` de buffer |
| `scar_copy_file_atomic` | `native/include/scar_codec_internal.h` | C/C++/CUDA | Cópia atômica `O_EXCL + fsync + rename` (snapshot `.best.uscar`) |
| `scar_atomic_file_open` | `native/include/scar_codec_internal.h` | C/C++ | Stream `FILE*` atômico (`O_EXCL`, zero write-`fopen`) |
| `scar_atomic_file_commit` | `native/include/scar_codec_internal.h` | C/C++ | Commit `fflush + fsync + fclose + rename` com rollback automático |
| `scar_atomic_file_abort` | `native/include/scar_codec_internal.h` | C/C++ | Rollback `fclose + unlink` de `ScarAtomicFile` |
| `scar_monotonic_seconds` | `native/include/scar_codec_internal.h` | C/C++/CUDA | Relógio monotônico único (`CLOCK_MONOTONIC`, segundos) |
| `scar_monotonic_ms` | `native/include/scar_codec_internal.h` | C/C++/CUDA | Relógio monotônico único (milissegundos) |
| `scar_grow_trigger_str` | `native/include/scar_codec_internal.h` | C/C++/CUDA | Rótulo curto/detalhado de `SCAR_GROW_TRIGGER_*` |
| `scar_cli_check_path_aliasing` | `native/include/scar_codec_internal.h` | C/C++/CUDA | Matriz fail-closed de anti-aliasing outputs × inputs em CLIs |
| `scar_unpack_le16_to_f32` | `native/include/scar_codec_internal.h` | C/C++/CUDA | Desempacotador LE16 FP16 -> FP32 simétrico a `scar_pack_f32_to_le16_finite_bytes` |
| `scar_unpack_le16_to_f32_sanitized` | `native/include/scar_codec_internal.h` | C/C++/CUDA | Desempacotador LE16 FP16 -> FP32 finito via `scar_core_f16_bits_to_f32_finite` (`NaN`/`±Inf` -> `0.0f`, paridade CPU + Metal + CUDA) |
| `scar_canonical_eval_run_backend` | `native/include/scar_model_layout.h` | C/C++/CUDA | Executor unificado de avaliação canônica `L_FY` + `SCache` $\mathcal{O}(1)$ (`AGENTS.md §4.3`) |
| `scar_cli_parse_f32_nonneg` | `native/include/scar_cli_args.h` | C/C++/CUDA | Parser fail-closed de `float >= 0` (rejeita `NaN`/`Inf`/`0x`/`-0.0`) |
| `scar_cli_parse_f32_bounded` | `native/include/scar_cli_args.h` | C/C++/CUDA | Parser fail-closed de `float` em `[min_v, max_v]` (inclusive `min_v < 0`) |
| `scar_cli_parse_u32_bounded` | `native/include/scar_cli_args.h` | C/C++/CUDA | Parser fail-closed de `uint32_t` em `[min_v, max_v]` |
| `scar_cli_parse_u64_bounded` | `native/include/scar_cli_args.h` | C/C++/CUDA | Parser fail-closed de `uint64_t` em `[min_v, max_v]` |
| `scar_cli_parse_u32_mult64` | `native/include/scar_cli_args.h` | C/C++/CUDA | Parser fail-closed de múltiplo exato de 64 em `[64, 65472]` |
| `scar_cli_is_help_arg` | `native/include/scar_cli_args.h` | C/C++/CUDA | Predicado único de flag `--help` / `-h` em loop de opções (nunca sequestra valores literais) |
| `scar_cli_is_flag_or_help_arg` | `native/include/scar_cli_args.h` | C/C++/CUDA | Predicado de rejeição de flags (`-h`/`--help`/`--*`) e strings vazias em caminhos/posicionais |
| `scar_cli_parse_path_arg` | `native/include/scar_cli_args.h` | C/C++/CUDA | Parser Lei 10 de argumento de caminho de arquivo (impede sequestro de flags como filename) |
| `scar_cli_cosine_lr_scale` | `native/include/scar_cli_args.h` | C/C++/CUDA | Resfriamento cosseno determinístico (Zero-Gaussiana) |
| `scar_cli_warmup_cosine_lr_scale` | `native/include/scar_cli_args.h` | C/C++/CUDA | Warmup linear determinístico + resfriamento cosseno (Zero-Gaussiana) |
| `scar_cli_default_ckpt_every` | `native/include/scar_cli_args.h` | C/C++/CUDA | Wrapper CLI sobre `scar_default_ckpt_every` (`>= 10` passos) |
| `scar_cli_should_update_best_cap` | `native/include/scar_cli_args.h` | C/C++/CUDA | Predicado único de atualização do par `.best` (`loss_tsallis_cap >= 0`) |
| `scar_cli_derive_best_sfield_path` | `native/include/scar_cli_args.h` | C/C++/CUDA | Derivação `<stem>.sfield.scar -> <stem>.best.sfield.scar` |
| `scar_cli_derive_best_uscar_path` | `native/include/scar_cli_args.h` | C/C++/CUDA | Derivação `<stem>.uscar -> <stem>.best.uscar` |
| `scar_cosine_similarity_f32_f64` | `native/include/scar_cli_args.h` | C/C++/CUDA | Cosseno FP64 fail-closed (`NaN`/`Inf` -> `0.0`, subnormal-safe `1e-300`) |
| `scar_auto_grow_resolve_plan` | `native/include/scar_operator_core.h` | C/C++/CUDA | Planejador único `Lean -> Titan` (7 eixos, CPU/CUDA) |
| `scar_auto_grow_tracker_update` | `native/include/scar_operator_core.h` | C/C++/CUDA | Rastreador único EMA de gatilhos `VORONOI_STALL` / `CAP_PLATEAU` |
| `SCAR_PARALLEL_MAX_WORKERS` | `native/include/scar_operator_core.h` | C/C++ | Teto canônico `16u` de workers do despachante multi-core `scar_parallel_chunks_run` |
| `ScarParallelChunkFn` | `native/include/scar_operator_core.h` | C/C++ | Callback de trabalho por chunk do despachante multi-core soberano |
| `scar_parallel_chunks_run` | `native/include/scar_operator_core.h` | C/C++ | Despachante multi-core reentrante (`Apple GCD` / `POSIX pthreads`, `SCAR_NUM_THREADS`, `0` malloc) |
| `scar_parallel_set_max_threads` | `native/include/scar_operator_core.h` | C/C++ | Controle atômico programático de limite de threads (`1..16`, `0 = auto/env`) |
| `scar_parallel_get_max_threads` | `native/include/scar_operator_core.h` | C/C++ | Leitor atômico de concorrência efetiva (override -> `SCAR_NUM_THREADS` -> CPUs online) |
| `SCAR_TEST_CHECK_TRUE` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Macro padrão fail-closed de asserção em suítes nativas |
| `scar_test_now_ms` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Wrapper monotônico em ms para testes |
| `scar_test_fmax_nan_prop_f64` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Máximo `FP64` propagador de `NaN`/`Inf` (jamais engole `NaN` como `fmax`/`if (v > m)`) |
| `scar_test_fmax_nan_prop_f32` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Máximo `FP32` propagador de `NaN`/`Inf` (jamais engole `NaN` como `fmaxf`/`if (v > m)`) |
| `scar_test_err_within_f64` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Predicado `NaN`-safe `scar_isfinite_f64(val) && scar_isfinite_f64(tol) && val <= tol` |
| `scar_test_find_cli_bin` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Resolvedor único `access(X_OK)` de binários CLI em `build/`, `build_san/` e CMake |
| `scar_test_cli_rejected_cleanly` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Predicado `WIFEXITED && 0 < WEXITSTATUS < 126` para rejeição CLI sem crash/127 |
| `scar_test_cos_f32` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Cosseno FP32 delegando a `scar_cosine_similarity_f32_f64` |
| `scar_test_v9_has_lid` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Predicado de presença de `layer_id` delegando a `scar_sfield_v9_find_desc` |
| `scar_test_reseal_v9_hdr_payload_only` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Resselo de `payload_crc32` + `hdr_crc32` em `.sfield.scar v9` (preserva `tensor_crc32`) |
| `scar_test_reseal_v9_crcs` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Resselo bounds-checked + alignment-safe de CRCs `.sfield.scar v9` |
| `scar_test_reseal_v6_crcs` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Resselo único de `payload_crc32` + `hdr_crc32` em `.scar v6` |
| `scar_test_reseal_uscar_v2_crcs` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Resselo único de `payload_crc32` + `hdr_crc32` em `.uscar v2` |
| `scar_test_all_finite_f32` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Verificação de finitude de array `float32` em testes |
| `scar_test_cos_strict_f64` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Cosseno estrito de paridade (rejeita `NaN`/`Inf` com `-1.0`) |
| `scar_test_check_2bit_ternary` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Wrapper de teste sobre `scar_ternary_matrix_validate_2bit` |
| `scar_test_build_m56_oblique_basis` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Construtor determinístico da base oblíqua `U_J`/`U_tilde_J` para testes `Behrens–Scharf` |
| `scar_test_fill_m56_oblique_frames` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Gerador determinístico de quadros `in_d_by_t` para testes `Behrens–Scharf` |
| `scar_test_fill_p4_nd_cube_and_spikes` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Gerador determinístico de volume 3D `SCARNDv1` + 4 spikes adversariais |
| `scar_test_fill_p5_sci2d_adversarial_field` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Gerador determinístico adversarial `SC2DSCAR v2` (18-décadas `1e-12/1e+6`, `G0`, `-0.0f`, `sNaN`, `±Inf`, subnormal) |
| `scar_test_write_npy_file` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Escritor atômico `.npy` v1/v2/v3 único para testes adversariais |
| `scar_test_write_npy_f32` | `native/tests/scar_test_common.h` | Tests (C11/ObjC++/CUDA) | Escritor atômico `.npy` `<f4` (Law 7 `sNaN`-safe via `scar_ld_u32`) para testes CLI |
| `scar_io_load_npy_f32` | `native/include/scar_physics_lab.h` | C/C++ | Carregador fail-closed `.npy` v1.0/v2.0/v3.0 (12 dtypes LE/BE, 1D–4D, `0-ULP` `<f4`) |
| `scar_io_detect_scientific_format_bytes` | `native/include/scar_physics_lab.h` | C/C++ | Detector por prefixo mágico (`FITS`, `NetCDF-3`, `NPY`, `HDF5/CDF5` fail-closed) |
| `scar_io_scientific_format_name` | `native/include/scar_physics_lab.h` | C/C++ | Rótulo canônico legível de `ScarSciFileFormat` |
| `scar_io_load_scientific_array_f32` | `native/include/scar_physics_lab.h` | C/C++ | Carregador científico unificado com auto-detecção mágica e auto-var `NetCDF-3` |
| `scar_sci_eval_metrics_f32` | `native/include/scar_physics_lab.h` | C/C++ | Avaliador único FP64 de RMSE/Rel-RMSE/MaxAbs/SNR, `NaN`/`sNaN` e `zero-bleed` |
| `scar_io_write_comparison_png_ex_f32` | `native/include/scar_physics_lab.h` | C/C++ | Escritor PNG zero-dep RFC 2083/1950/1951 com orientação `flip_y` (`origin='lower'` FITS/CF) |
| `scar_io_write_comparison_png_f32` | `native/include/scar_physics_lab.h` | C/C++ | Wrapper top-down (`flip_y=0`) sobre `scar_io_write_comparison_png_ex_f32` |
| `scar_resolve_tmpdir` | `native/include/scar_containers.h` | C/C++ | Resolvedor canônico de diretório temporário (`SCAR_TEST_TMPDIR -> /tmp -> TMPDIR -> build/test_tmp`) |
| `scar_st_le64` | `native/include/scar_codec_internal.h` | C/C++ | Escrita little-endian alignment-safe `uint64_t` |
| `scar_checked_align_pow2_u64` | `native/include/scar_codec_internal.h` | C/C++ | Alinhamento `uint64_t` potência de 2 *overflow-safe* |
| `scar_test_qw4_fill_harmonic` | `native/tests/scar_qw4_test_fixture.h` | C/C++ | Gerador harmônico determinístico Zero-Gaussiana de fixtures Qwen4-SCache |
| `scar_test_qw4_encode_mat` | `native/tests/scar_qw4_test_fixture.h` | C/C++ | Codificador de matriz `SC2DSCAR v2` estendido de teste |
| `scar_test_qw4_build_full_fixture` | `native/tests/scar_qw4_test_fixture.h` | C/C++ | Construtor de bundle sintético completo Qwen4-SCache (DeltaNet+SCache+MoE+HC4+PLE+BPE+`.uscar v2`) |
| `scar_test_qw4_build_full_fixture_ex` | `native/tests/scar_qw4_test_fixture.h` | C/C++ | Construtor parametrizado (`FINAL_NORM` ou `FINAL_HC` raiz `lowrank=5*D` sem `FINAL_NORM`) |
| `SCAR_TEST_QW4_FIX_FINAL_HC` | `native/tests/scar_qw4_test_fixture.h` | C/C++ | Bitmask flag `1` de fixture Qwen4-SCache: emite `FINAL_HC` raiz (`lowrank=5*D`) sem `FINAL_NORM` |
| `SCAR_TEST_QW4_FIX_RAW_F16_T2` | `native/tests/scar_qw4_test_fixture.h` | C/C++ | Bitmask flag `2` de fixture Qwen4-SCache: promove projeções da allowlist Tier-2 para `RAW_FP16` |
| `SCAR_TEST_QW4_FIX_BAD_RAW_F16_QKV` | `native/tests/scar_qw4_test_fixture.h` | C/C++ | Bitmask flag `4` adversarial: força `RAW_FP16` em `DN_IN_QKV` fora da allowlist (deve ser rejeitado fail-closed) |
| `SCAR_TEST_QW4_FIX_BAD_NAN_F16` | `native/tests/scar_qw4_test_fixture.h` | C/C++ | Bitmask flag `8` adversarial: injeta `0x7E00` (`qNaN`) em `DN_IN_A` `RAW_FP16` (deve ser rejeitado fail-closed) |
| `SCAR_TEST_QW4_FIX_APEX_HEADS_F16` | `native/tests/scar_qw4_test_fixture.h` | C/C++ | Bitmask flag `64`: emite `EMBED_TOKENS` e `LM_HEAD` separados em `RAW_FP16` |
| `SCAR_TEST_QW4_FIX_APEX_TIED_HEAD` | `native/tests/scar_qw4_test_fixture.h` | C/C++ | Bitmask flag `128`: emite `EMBED_TOKENS` amarrado em `RAW_FP16` sem `LM_HEAD` separado |
| `SCAR_TEST_QW4_FIX_TWISTED_E8_MOE` | `native/tests/scar_qw4_test_fixture.h` | C/C++ | Bitmask flag `256`: codifica projeções densas e experts MoE nos modos `Twisted-E8` (`Dual`/`Race4`/`Triple`) |
| `SCAR_TEST_QW4_FIX_BAD_NAN_EMBED` | `native/tests/scar_qw4_test_fixture.h` | C/C++ | Bitmask flag `512` adversarial: injeta `0x7E00` (`qNaN`) em `EMBED_TOKENS` `RAW_FP16` (rejeição fail-closed) |
| `SCAR_TEST_QW4_FIX_HC_INT4` | `native/tests/scar_qw4_test_fixture.h` | C/C++ | Bitmask flag `1024`: codifica as 6 matrizes HC `{DOWN,UP}` (`FINAL_HC` + `ATTN`/`MLP`) como `INT4_BLK64` `SC2D_BLOB` |
| `SCAR_TEST_QW4_FIX_WAVE_U2B_CODECS` | `native/tests/scar_qw4_test_fixture.h` | C/C++ | Bitmask flag `2048`: codifica `embed`/`dense`/`MoE` nos modos Wave U2B (`JOINT_RACE4_E8`, `E8H_12B`, `HOLO4_E8H_14B`) |
| `scar_test_qw4_build_full_fixture_custom` | `native/tests/scar_qw4_test_fixture.h` | C/C++ | Construtor parametrizado (`SCAR_TEST_QW4_FIX_*` bitmask, `moe_inter`, `top_k`, `include_moe`) de fixtures Qwen4 |
| `scar_dst_path_reject_nonreg` | `native/include/scar_codec_internal.h` | C/C++ | Guarda Law-10 `lstat(!S_ISREG \|\| errno != ENOENT)` fail-closed contra symlinks/diretórios/FIFOs/`ELOOP`/`EACCES` antes de escrita atômica (`scar_container.c` + `scar_operator_core.c` + `scar_qw4_containers.c` 4×) |
| `scar_open_regular_nofollow_at_fd` | `native/include/scar_codec_internal.h` | C/C++ | Abertura segura `fstatat(S_ISREG)` + `openat(O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC)` + `fstat(dev/ino)` + `st_nlink==1` opcional |
| `scar_open_regular_nofollow_fd` | `native/include/scar_codec_internal.h` | C/C++ | Wrapper `AT_FDCWD` sobre `scar_open_regular_nofollow_at_fd` |
| `SCAR_POSIX_IO_MAX_CHUNK` | `native/include/scar_codec_internal.h` | C/C++ | Teto único `256 MiB` por syscall `read`/`pread`/`write` prevenindo `EINVAL` Darwin `>= 2 GiB` |
| `scar_read_exact_fd` | `native/include/scar_codec_internal.h` | C/C++ | Leitor exato EINTR-safe em descritor POSIX em fatias `SCAR_POSIX_IO_MAX_CHUNK` |
| `scar_pread_exact_fd` | `native/include/scar_codec_internal.h` | C/C++ | Leitor `pread()` exato `EINTR`/short-read/EOF fail-closed com guardas `scar_range_in_bounds_u64` & `INT64_MAX` |
| `scar_fd_enable_direct_nocache` | `native/include/scar_codec_internal.h` | C/C++ | Configurador único `F_RDAHEAD=0` + `F_NOCACHE=1` anti-poluição UBC |
| `scar_verify_eof_fd` | `native/include/scar_codec_internal.h` | C/C++ | Sonda EOF EINTR-safe contra crescimento concorrente de arquivo |
| `scar_read_regular_file_bounded_ex` | `native/include/scar_codec_internal.h` | C/C++ | Leitor bounds-checked `[min, max]` + `scar_verify_eof_fd` + NUL-terminado (`nofollow=1` estrito / `nofollow=0` HF Hub snapshots) |
| `scar_read_regular_file_bounded` | `native/include/scar_codec_internal.h` | C/C++ | Wrapper `nofollow=1` (`O_NOFOLLOW`) sobre `scar_read_regular_file_bounded_ex` |
| `scar_secure_zero_mem` | `native/include/scar_codec_internal.h` | C/C++/CUDA | Zeroização `volatile uint8_t*` anti-DSE |
| `SCAR_NOINLINE` | `native/include/scar_codec_internal.h` | C/C++ | Atributo portátil `noinline` para isolar frames grandes de caminhos frios fora do prólogo do hot path |
| `SCAR_TEST_QW4_FIX_SPLIT_MOE_BLOB` | `native/tests/scar_qw4_test_fixture.h` | `C11/C++20` | Bitmask `16`: empacota `MOESLAB1` não-contíguo `gate_up` antes de `down` para exercitar Split-Blob `pread` |
| `SCAR_TEST_QW4_FIX_NO_HC_NO_NORM` | `native/tests/scar_qw4_test_fixture.h` | `C11/C++20` | Bitmask `32`: omite `HC` + `INPUT_NORM` + `POST_ATTN_NORM` para exercitar `norm_in == d_batch_h_state @ norm_in_off > 0` |

### Estado 2 — Uso Único (`<= 1` uso direto ou `1` TU local, Alvo de Promoção Definido)
| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `scar_arena_init_ext` | `native/include/scar_scientific_codec.h` | API pública de arena sobre buffer externo 64B via `scar_align64_uptr` |
| `scar_canonical_eval_print_summary` | `native/include/scar_codec_internal.h` | Overlay `scar_b2b` |
| `scar_cli_parse_f64_nonneg` | `native/include/scar_cli_args.h` | `1×` em `scar_cli.c` via `cli_parse_common_sci_flag` |
| `scar_test_fill_m56_decode_matrix` | `native/tests/scar_test_common.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_test_fill_p4_szr6_dtype_buf` | `native/tests/scar_test_common.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_test_fill_p5_compressible_lossless_field` | `native/tests/scar_test_common.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_test_fill_p5_subnormal_3d_cube` | `native/tests/scar_test_common.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_cli_parse_i32_bounded` | `native/include/scar_cli_args.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_test_fill_m56_quant_blocks16` | `native/tests/scar_test_common.h` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |

### Estado 3 — Dívida DRY Aberta
- **0 itens.**
