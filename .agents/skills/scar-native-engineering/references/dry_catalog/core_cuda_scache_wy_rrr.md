# Catálogo DRY — Core CUDA — `scar_cuda_common.cuh` (`SCache`, `Chunkwise WY`, `Biorth`, `RRR`, `Tsallis-1.5`, Reduções `.shared`)

> [← Voltar ao Índice Principal do Catálogo DRY](../dry_symbol_catalog.md) · **Categoria `CORE8`** · **`23` Estado 1 + `68` Estado 2 = `91` símbolos (`0` Estado 3)**

### Estado 1 — Canônico Compartilhado (`>= 2` usos ativos)

| Símbolo Canônico | Fonte Única | Alvos | Contrato / Papel |
| :--- | :--- | :--- | :--- |
| `scar_dev_rolled64_col` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Rotação intra-bloco-64 de coluna da onda causal em device (`.cuh` + overlay `scar_b2b`) |
| `scar_dev_fetch_causal_byte` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Leitor causal de byte sobre janela + `recent_bytes[<=64]` em device |
| `ScarDevCausalWindow` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Janela causal extraída (`id0`, 6 lags, `rep1..3`, span de morfema; `2` `.cu`) |
| `SCAR_CUDA_CHECK` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Checagem fail-closed de `cudaError_t` com diagnóstico |
| `SCAR_FULL_WARP_MASK` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Máscara `0xFFFFFFFFu` de warp completo em shuffles |
| `scar_cuda_malloc_async` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Alocação VRAM stream-ordered `cudaMallocAsync` com fallback seguro |
| `scar_cuda_free_async` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Liberação VRAM stream-ordered `cudaFreeAsync` com nulificação |
| `scar_warp_reduce_sum` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Redução warp-level soma FP32 via `__shfl_xor_sync` |
| `scar_warp_reduce_max` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Redução warp-level máximo `fmaxf` FP32 via `__shfl_xor_sync` |
| `scar_warp_reduce_max_i32` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Redução warp-level máximo `int` via `__shfl_xor_sync` (expoentes ancorados Dekker-WMMA) |
| `scar_dev_zero_tile_64x64_256t` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Zero-fill cooperativo `256T` de patch global `64x64` |
| `ScarCudaArenaBuilder` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Construtor 64B-alinhado *overflow-safe* para arenas VRAM/pinned |
| `scar_cuda_ptr_is_device_aligned` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Validador UVA + alinhamento potência-de-2 Zero-Sync fail-closed (`scar_scientific_cuda.cu` + overlay `scar_b2b`) |
| `scar_cuda_grid1d_cap` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Teto de grid 1D `<= 65535` para grid-stride loops CUDA (`scar_scientific_cuda.cu` + overlay `scar_b2b`) |
| `SCAR_CUDA_CYCLE_CHUNK_PULSES_DEFAULT` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Orçamento padrão `4096u` de pulsos por chunk nos Estágios 4 & 7 (`M5.14a`, `scar_cuda_common.cuh` + overlay `scar_b2b`) |
| `scar_cuda_effective_cycle_chunk_pulses` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Normalizador fail-closed de tamanho efetivo de chunk `min(max_P, req ? req : 4096u)` (`.cuh` + overlay `scar_b2b`) |
| `ScarFp16Stage128xNK32` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Estágio SMEM `128xTileN x K=32` 1-slice FP16 (`ldm=40`, 16B-alinhado) |
| `ScarFp16MmaAcc32xN` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Acumuladores `32xWarpN` (`mma` regs em `sm_80+`, `wmma` em `sm_70..75`) |
| `scar_cuda_upload_sci_luts_async` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Upload assíncrono stateless de LUTs canônicas `E8`/`D4`/`signs64` + opcional `E8H-10b` (`d_e8h10_lut_opt = nullptr`; zero globais em VRAM) |
| `scar_dev_coop256_reduce_max_u32` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Redução cooperativa `max_u32` 256T em `.shared` puro Law-6 |
| `scar_dev_coop128_reduce_max_u32` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Redução cooperativa `max_u32` 128T em `.shared` puro Law-6 |
| `scar_dev_coop256_reduce_max_i32` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Redução cooperativa `max_i32` 256T em `.shared` puro Law-6 |
| `scar_dev_coop_tsallis15_select_qmc_u32` | `native/src/core/cuda/scar_cuda_common.cuh` | CUDA | Seleção determinística `Tsallis-1.5 + Noble-8 QMC` cooperativa em `.shared` puro |

### Estado 2 — Uso Único em Header/Shader Compartilhado (`<= 1` consumidor ativo)

| Símbolo (`<= 1` / Local) | Local Atual | Alvo de Promoção no 2º Consumidor |
| :--- | :--- | :--- |
| `scar_dev_load_ngram_weights` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_extract_causal_window` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_eval_byte_wave_col` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_eval_morpheme_span_col` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_RRR_PER_BATCH_META_FLOATS` | `native/src/core/cuda/scar_cuda_common.cuh` | `8ULL` metadados por batch do `Online RRR` paralelo, `1×` em `scar_rrr_per_batch_work_floats` |
| `SCAR_BEHRENS_BWD_MAX_CTAS` | `native/src/core/cuda/scar_cuda_common.cuh` | `256u` teto de CTAs da redução parcial sem atômicos `Behrens–Scharf`, overlay `scar_b2b` |
| `scar_scache_can_ring_banded` | `native/src/core/cuda/scar_cuda_common.cuh` | Predicado de elegibilidade `Banded Ring` `is_mh && rl<=512`, `1×` em `scar_scache_use_split_rb_fast` |
| `SCAR_RING_BANDED_MAX_RL` | `native/src/core/cuda/scar_cuda_common.cuh` | Teto `512u` de `ring_len` elegível ao `Banded Ring` `Dekker-WMMA`, `1×` em `scar_scache_can_ring_banded` |
| `scar_scache_can_biorth_bucket` | `native/src/core/cuda/scar_cuda_common.cuh` | Predicado de elegibilidade `2-Stage Biorth` `bbuckets>=2 && spb<=64`, `1×` em `scar_scache_use_split_rb_fast` |
| `scar_dev_biorth_pack_max_u64` | `native/src/core/cuda/scar_cuda_common.cuh` | Empacotador `uint64_t` ordenável para `atomicMax` com tie-break determinístico menor `s`, `1×` em `scar_biorth_bucket_fwd_kernel` (`overlay byte-od/scar_b2b`) |
| `scar_dev_atomic_max_u64` | `native/src/core/cuda/scar_cuda_common.cuh` | `atomicMax` portátil `uint64_t` via `atomicCAS` para `sm_75..120`, `1×` em `scar_biorth_bucket_fwd_kernel` (`overlay byte-od/scar_b2b`) |
| `scar_dev_behrens_scharf_clean128_inplace` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `cuda_bus_concat_hf_hw` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `cuda_scache_mh_inner_bus_inject_fwd` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `cuda_scache_mh_inner_accum_dx_hf_hw` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_WY_CKPT_SLOTS_DEFAULT` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_wy_use_tiled16` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_rrr_per_batch_work_floats` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_RING_BANDED_TILE_Q` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_biorth_cos_better` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_biorth_unpack_max_u64` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_find_batch_for_pulse` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `cuda_scache_mh_inner_prep_qkv_fwd` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `cuda_scache_mh_inner_bus_uninject_and_sat_bwd` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `cuda_scache_mh_inner_prep_qkv_bwd` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_WY_CKPT_SLOTS_LEGACY` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_WY_CKPT_RSV_SLOTS` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_WY_CKPT_SLOTS_MIN` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_wy_default_ckpt_slots` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_wy_effective_bwd_chunk_size` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_wy_ckpt_plan` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_BIORTH_BUCKET_SMEM_MAX` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_scache_use_split_rb_fast` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_biorth_hash_bucket` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_coop128_ghost_select_qmc_u32` | `native/src/core/cuda/scar_cuda_common.cuh` | Seletor `128T` `Ghost-Jump` penalizado `Tsallis-1.5 + Noble-8 QMC`, overlay `scar_b2b` |
| `scar_dev_tri_half_u64` | `native/src/core/cuda/scar_cuda_common.cuh` | `n*(n+1)/2` sem overflow `u64` até `6074000999ULL`, interno em `scar_dev_decode_tri_pair` |
| `SCAR_NS_SPLITK_MIN_DIM` | `native/src/core/cuda/scar_cuda_common.cuh` | `1024`, dimensão mínima `D` para ativar Split-K no Gram `Newton–Schulz`, `1×` em `scar_cuda_launch_ns_tile32_steps` |
| `SCAR_NS_SPLITK_MAX_TILES` | `native/src/core/cuda/scar_cuda_common.cuh` | `64`, teto de tiles `32`-linhas para Split-K `Newton–Schulz`, `1×` em `scar_cuda_launch_ns_tile32_steps` |
| `SCAR_NS_SPLITK_TARGET_CTAS` | `native/src/core/cuda/scar_cuda_common.cuh` | `128`, meta de CTAs em `A100/H100` para Split-K `Newton–Schulz`, `1×` em `scar_cuda_launch_ns_tile32_steps` |
| `SCAR_NS_SPLITK_MIN_DIM_PER_PART` | `native/src/core/cuda/scar_cuda_common.cuh` | `256`, colunas mínimas por partição Split-K `Newton–Schulz`, `1×` em `scar_cuda_launch_ns_tile32_steps` |
| `scar_cuda_ptr_is_device_or_managed` | `native/src/core/cuda/scar_cuda_common.cuh` | `1×` interno em `scar_cuda_ptr_is_device_aligned`; promover para Estado 1 no 2º uso direto |
| `scar_dev_coop128_reduce_max_i32` | `native/src/core/cuda/scar_cuda_common.cuh` | Redução cooperativa `max_i32` 128T em `.shared` puro Law-6, `1×` em `scar_qw4_cuda.cu` |
| `SCAR_MUON_NS_B` | `native/src/core/cuda/scar_cuda_common.cuh` | `-4.7750`, coeficiente `b` de `Newton–Schulz`, overlay `scar_b2b` |
| `SCAR_MUON_NS_C` | `native/src/core/cuda/scar_cuda_common.cuh` | `2.0315`, coeficiente `c` de `Newton–Schulz`, overlay `scar_b2b` |
| `scar_cuda_verbose_err_enabled` | `native/src/core/cuda/scar_cuda_common.cuh` | Flag cacheada de log detalhado de erro CUDA, `1×` em `.cuh` |
| `scar_ptx_ldmatrix_x4_a16x16` | `native/src/core/cuda/scar_cuda_common.cuh` | `ldmatrix.x4` A 16x16 `sm_80+`, `1×` interno em `scar_dev_fp16_mma_step_32xN_k32` |
| `scar_ptx_ldmatrix_x4_b16x16` | `native/src/core/cuda/scar_cuda_common.cuh` | `ldmatrix.x4` B 16x16 `sm_80+`, `1×` interno em `scar_dev_fp16_mma_step_32xN_k32` |
| `ScarFp16MmaSmem128x64K32` | `native/src/core/cuda/scar_cuda_common.cuh` | SMEM 2-estágios `30.0 KiB` + `c_acc[64][64]` `+0 B`, `1×` em `scar_e8_vernier_bwd_dxrot_1slice_kernel` |
| `scar_dev_splitk_chunk_range_u64` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_tile64_vec4_aligned` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_cuda_env_flag_cached` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_NS_SPLITK_MAX_PARTS` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_decode_tri_pair` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_zero_tile_256t` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_cp_async_wait_group` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_fp16_mma_acc_init` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_fp16_mma_for_each_elem_32xN` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_warp_reduce_sum_u32` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_swizzle_grid2d_group_x` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_prefetch_32x64_swizzled_256t` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_store_32x64_swizzled_256t` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_load_reg8_from_swizzled_32x64_256t` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_MUON_NS_A` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `SCAR_FP16_1SLICE_RANGE_MAX` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_cp_async_cg_16b_zero` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_cp_async_commit_group` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `ScarFp16MmaSmem128x128K32` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |
| `scar_dev_fp16_mma_step_32xN_k32` | `native/src/core/cuda/scar_cuda_common.cuh` | Núcleo aberto (`<=1` uso externo pós-separação Titan B2B) |

### Estado 3 — Dívida DRY Aberta

- **0 itens.**
