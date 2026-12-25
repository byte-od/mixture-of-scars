# Catálogo Canônico 3-Estados de Símbolos DRY (`native/`) — Índice Principal

> [!IMPORTANT]
> **Consulta Obrigatória no Passo 0b (`AGENTS.md §4.1` & `SKILL.md §5`):**
> Antes de escrever, corrigir ou otimizar qualquer constante, struct ABI, validador, redução GPU, solver, primitiva matemática ou helper em `native/`, localize o shard correspondente nas tabelas abaixo (todos os 16 shards têm `< 44 KiB` e cabem em **1 única leitura**):
> 1. **Estado 1 — Canônico Compartilhado (`>= 2` usos ativos não-comentário):** reuso **obrigatório**, **zero bypass** (jamais escreva fórmula/constante/loop manual local).
> 2. **Estado 2 — Uso Único (`<= 1` uso ativo em header compartilhado, oráculo exclusivo de teste, ou helper `static` restrito a `1` TU):** ao surgir o **2º consumidor** (ou 2º TU no caso de helper local), é **obrigatório promover primeiro** para o alvo designado (precedência **DRY-First**) e mover a entrada para o Estado 1 na mesma entrega.
> 3. **Estado 3 — Dívida DRY Aberta:** deve permanecer **`0` itens**. Todo símbolo listado nos 16 shards em `./dry_catalog/*.md` (1 símbolo verbatim por linha), a ausência de dívida em `### Estado 3` **e** as contagens deste índice são validados automaticamente contra código ativo (sem comentários) em [verify_native_gates.sh](../scripts/verify_native_gates.sh) (**Gate 3/5 — DRY Catalog Drift & Index Check**, fail-closed). Após editar qualquer shard, execute `zsh .agents/skills/scar-native-engineering/scripts/sync_dry_catalog_index.sh`.
>
> **Regra Inviolável de GPU:** toda abstração compartilhada consiste exclusivamente em **constantes *compile-time* (`#define`/`constexpr`) e funções *inline*/*device* sem estado (`SCAR_M2E_FN`/`SCAR_HD`/`SCAR_DEV`) — ZERO variáveis globais mutáveis em VRAM**.

---

## 1. Índice Rápido por Categoria (`16` Shards · `1819` E1 + `604` E2 = `2423` Símbolos · `0` E3)

| Cat | Shard | E1 | E2 | E3 | Total | Escopo & Palavras-Chave |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `A` | [`dry_catalog/cat_a_math_ieee754.md`](./dry_catalog/cat_a_math_ieee754.md) | `184` | `26` | `0` | `210` | IEEE-754, `2^E` Sterbenz–Dekker, normas, conversores `0-ULP`, `SZR6` dtypes, Cholesky/Jacobi, `Ruiz` |
| `B` | [`dry_catalog/cat_b_frontend_tsallis.md`](./dry_catalog/cat_b_frontend_tsallis.md) | `76` | `22` | `0` | `98` | `ByteShockFrontEnd`, ondas/lags, `F2 CSR`, `HEAD_SCALARS`, `Tsallis-1.5` $L_{\text{FY}}$, `Gate G0/S1/S2` |
| `C1` | [`dry_catalog/cat_c1_scache_core.md`](./dry_catalog/cat_c1_scache_core.md) | `96` | `72` | `0` | `168` | `SCache` $\mathcal{O}(1)$ Core, `Chunkwise WY`, `Biorthogonal`, `Behrens–Scharf`, `GoldenSlice`, `Ghost-Jump` |
| `C2a` | [`dry_catalog/cat_c2a_qw4_scache_biorth.md`](./dry_catalog/cat_c2a_qw4_scache_biorth.md) | `129` | `20` | `0` | `149` | `SCache MH` BiorthogonalDualWheel, `knorm`, `Online RRR`, `Score Precomp`, `W_fast` |
| `C2b` | [`dry_catalog/cat_c2b_qw4_ring_banks_hier.md`](./dry_catalog/cat_c2b_qw4_ring_banks_hier.md) | `88` | `6` | `0` | `94` | `ScarRingBank`, `d_sc_meta`, `MasterCtrlRing` Cauchy–Schwarz & Poda |
| `D1` | [`dry_catalog/cat_d1_e8_d4_ternary_cayley_mos.md`](./dry_catalog/cat_d1_e8_d4_ternary_cayley_mos.md) | `184` | `72` | `0` | `256` | `Gosset E8`, `D4 VQ4`, `FWHT-64`, ternário $C^1$ `2-bit`, `UVV(8,16)`, `Cayley`, `MoS`, `PointScarFlow 3D` |
| `D2` | [`dry_catalog/cat_d2_sci2d_nd_codecs.md`](./dry_catalog/cat_d2_sci2d_nd_codecs.md) | `100` | `15` | `0` | `115` | `SC2DSCAR v2/v3`, `SCARNDv1`, `SZR6 v2`, `BLOCK_MEAN_F16`, `Ruiz` bilateral, GPU encode/decode/gather |
| `E1` | [`dry_catalog/cat_e1_cuda_common.md`](./dry_catalog/cat_e1_cuda_common.md) | `93` | `131` | `0` | `224` | `scar_cuda_common.cuh`, `Dekker-WMMA`, `MGS2`, `sd_red` `.shared`, `FWHT-64`, `WY`/`SCache` device helpers |
| `E2` | [`dry_catalog/cat_e2_gpu_abi_cuda_engines.md`](./dry_catalog/cat_e2_gpu_abi_cuda_engines.md) | `89` | `37` | `0` | `126` | `scar_gpu_abi_structs.inc`, `scar_scientific_cuda.cu`, `scar_qw4_cuda.cu`, overlay `scar_b2b` |
| `E3a` | [`dry_catalog/cat_e3a_metal_core.md`](./dry_catalog/cat_e3a_metal_core.md) | `88` | `34` | `0` | `122` | `scar_metal_loader.h`, `scar_metal_infer.mm`, `scar_scientific_metal.mm`, MSL Core (`MslDdExp`, `half4` E8, `Ruiz`, `Oblique`) |
| `E3b` | [`dry_catalog/cat_e3b_metal_qw4.md`](./dry_catalog/cat_e3b_metal_qw4.md) | `71` | `73` | `0` | `144` | `scar_qw4_metal.mm`, `k_qw4_*`/`msl_qw4_*` MSL (`simdgroup_matrix`, `SCache MH`, `DeltaNet`, `MoE Slab-Stream`, `S3-FIFO`) |
| `F1` | [`dry_catalog/cat_f1_core_containers_law1.md`](./dry_catalog/cat_f1_core_containers_law1.md) | `116` | `26` | `0` | `142` | Containers Core `mmap`, Lei 1, `.scar v6`, `SCARFD10`, `.uscar v2`, `.stel`, `.scarshard`, `SZR6` |
| `F2` | [`dry_catalog/cat_f2_qw4_containers.md`](./dry_catalog/cat_f2_qw4_containers.md) | `163` | `17` | `0` | `180` | `SCARQW41`, `SCARENG1`, `SCARBPE1`, `SCARQW4S v1/v2`, `SCARQW4P`, `Safetensors`, `ScarJsonCursor` |
| `F3a` | [`dry_catalog/cat_f3a_qw4_engine.md`](./dry_catalog/cat_f3a_qw4_engine.md) | `112` | `7` | `0` | `119` | `scar_qw4_engine.h`, `scar_qw4_internal.h`, `ScarRingBank` engine, `SCARQW4C` calib, `spec_verify` |
| `F3b` | [`dry_catalog/cat_f3b_qw4_agent.md`](./dry_catalog/cat_f3b_qw4_agent.md) | `87` | `16` | `0` | `103` | `scar_qw4_agent.h`, `scar_qw4_tool_common.h`, `scar_qw4_convert.c`, `PrefixCache`, `TokenDrafter`, ChatML/SSE |
| `G` | [`dry_catalog/cat_g_io_cli_autogrow_tests.md`](./dry_catalog/cat_g_io_cli_autogrow_tests.md) | `143` | `30` | `0` | `173` | I/O atômico `O_EXCL`, `scar_paths_may_alias`, alinhamento `64B`, overflow-safe, `scar_cli_args.h`, `Auto-Grow`, `scar_test_common.h` |
| **Total** | **`16` shards em `./dry_catalog/`** | **`1819`** | **`604`** | **`0`** | **`2423`** | Todos `< 44 KiB` (leitura em 1 passo) |

---

## 2. Índice Reverso por Arquivo-Fonte (`native/...` → Shard)

Ao editar qualquer arquivo em `native/`, abra diretamente o(s) shard(s) listado(s) abaixo:

| Arquivo-Fonte em `native/` | Shards (contagem `E1/E2`) | Total |
| :--- | :--- | :---: |
| `native/include/scar_api.h` | [`C1`](./dry_catalog/cat_c1_scache_core.md) (`1/0`), [`C2a`](./dry_catalog/cat_c2a_qw4_scache_biorth.md) (`2/0`), [`D1`](./dry_catalog/cat_d1_e8_d4_ternary_cayley_mos.md) (`2/0`), [`F1`](./dry_catalog/cat_f1_core_containers_law1.md) (`8/6`), [`G`](./dry_catalog/cat_g_io_cli_autogrow_tests.md) (`3/0`) | `22` |
| `native/include/scar_cli_args.h` | [`G`](./dry_catalog/cat_g_io_cli_autogrow_tests.md) (`15/2`) | `17` |
| `native/include/scar_codec_internal.h` | [`A`](./dry_catalog/cat_a_math_ieee754.md) (`2/0`), [`B`](./dry_catalog/cat_b_frontend_tsallis.md) (`4/0`), [`C1`](./dry_catalog/cat_c1_scache_core.md) (`1/0`), [`D1`](./dry_catalog/cat_d1_e8_d4_ternary_cayley_mos.md) (`11/0`), [`D2`](./dry_catalog/cat_d2_sci2d_nd_codecs.md) (`11/0`), [`F1`](./dry_catalog/cat_f1_core_containers_law1.md) (`22/1`), [`F2`](./dry_catalog/cat_f2_qw4_containers.md) (`20/2`), [`F3a`](./dry_catalog/cat_f3a_qw4_engine.md) (`1/0`), [`G`](./dry_catalog/cat_g_io_cli_autogrow_tests.md) (`67/1`) | `143` |
| `native/include/scar_containers.h` | [`F1`](./dry_catalog/cat_f1_core_containers_law1.md) (`15/0`), [`G`](./dry_catalog/cat_g_io_cli_autogrow_tests.md) (`7/0`) | `22` |
| `native/include/scar_gpu_abi_structs.inc` | [`C2b`](./dry_catalog/cat_c2b_qw4_ring_banks_hier.md) (`1/0`), [`E2`](./dry_catalog/cat_e2_gpu_abi_cuda_engines.md) (`36/0`) | `37` |
| `native/include/scar_math_2e.h` | [`A`](./dry_catalog/cat_a_math_ieee754.md) (`44/6`), [`B`](./dry_catalog/cat_b_frontend_tsallis.md) (`17/3`), [`C1`](./dry_catalog/cat_c1_scache_core.md) (`3/12`), [`D1`](./dry_catalog/cat_d1_e8_d4_ternary_cayley_mos.md) (`18/10`), [`D2`](./dry_catalog/cat_d2_sci2d_nd_codecs.md) (`5/0`), [`F1`](./dry_catalog/cat_f1_core_containers_law1.md) (`5/0`) | `123` |
| `native/include/scar_math_2e_core.inc` | [`A`](./dry_catalog/cat_a_math_ieee754.md) (`105/8`), [`B`](./dry_catalog/cat_b_frontend_tsallis.md) (`46/12`), [`C1`](./dry_catalog/cat_c1_scache_core.md) (`72/15`), [`C2a`](./dry_catalog/cat_c2a_qw4_scache_biorth.md) (`123/20`), [`C2b`](./dry_catalog/cat_c2b_qw4_ring_banks_hier.md) (`87/6`), [`D1`](./dry_catalog/cat_d1_e8_d4_ternary_cayley_mos.md) (`98/19`), [`D2`](./dry_catalog/cat_d2_sci2d_nd_codecs.md) (`41/7`), [`E2`](./dry_catalog/cat_e2_gpu_abi_cuda_engines.md) (`21/4`), [`F1`](./dry_catalog/cat_f1_core_containers_law1.md) (`34/1`), [`F2`](./dry_catalog/cat_f2_qw4_containers.md) (`62/9`), [`F3a`](./dry_catalog/cat_f3a_qw4_engine.md) (`4/0`) | `794` |
| `native/include/scar_model_layout.h` | [`B`](./dry_catalog/cat_b_frontend_tsallis.md) (`4/1`), [`C1`](./dry_catalog/cat_c1_scache_core.md) (`3/1`), [`D1`](./dry_catalog/cat_d1_e8_d4_ternary_cayley_mos.md) (`27/16`), [`F1`](./dry_catalog/cat_f1_core_containers_law1.md) (`15/0`), [`G`](./dry_catalog/cat_g_io_cli_autogrow_tests.md) (`1/0`) | `68` |
| `native/include/scar_operator_core.h` | [`A`](./dry_catalog/cat_a_math_ieee754.md) (`10/0`), [`B`](./dry_catalog/cat_b_frontend_tsallis.md) (`2/0`), [`C1`](./dry_catalog/cat_c1_scache_core.md) (`9/0`), [`D1`](./dry_catalog/cat_d1_e8_d4_ternary_cayley_mos.md) (`20/1`), [`D2`](./dry_catalog/cat_d2_sci2d_nd_codecs.md) (`4/0`), [`F1`](./dry_catalog/cat_f1_core_containers_law1.md) (`15/0`), [`G`](./dry_catalog/cat_g_io_cli_autogrow_tests.md) (`7/0`) | `68` |
| `native/include/scar_physics_lab.h` | [`G`](./dry_catalog/cat_g_io_cli_autogrow_tests.md) (`7/0`) | `7` |
| `native/include/scar_qw4_agent.h` | [`E2`](./dry_catalog/cat_e2_gpu_abi_cuda_engines.md) (`1/0`), [`F3b`](./dry_catalog/cat_f3b_qw4_agent.md) (`80/5`) | `86` |
| `native/include/scar_qw4_containers.h` | [`C2a`](./dry_catalog/cat_c2a_qw4_scache_biorth.md) (`1/0`), [`F2`](./dry_catalog/cat_f2_qw4_containers.md) (`80/2`) | `83` |
| `native/include/scar_qw4_engine.h` | [`C2a`](./dry_catalog/cat_c2a_qw4_scache_biorth.md) (`3/0`), [`E2`](./dry_catalog/cat_e2_gpu_abi_cuda_engines.md) (`29/0`), [`F3a`](./dry_catalog/cat_f3a_qw4_engine.md) (`80/5`) | `117` |
| `native/include/scar_qw4_internal.h` | [`E2`](./dry_catalog/cat_e2_gpu_abi_cuda_engines.md) (`1/0`), [`F2`](./dry_catalog/cat_f2_qw4_containers.md) (`1/0`), [`F3a`](./dry_catalog/cat_f3a_qw4_engine.md) (`26/2`) | `30` |
| `native/include/scar_scientific_codec.h` | [`C1`](./dry_catalog/cat_c1_scache_core.md) (`4/0`), [`D2`](./dry_catalog/cat_d2_sci2d_nd_codecs.md) (`39/4`), [`E2`](./dry_catalog/cat_e2_gpu_abi_cuda_engines.md) (`1/0`), [`F1`](./dry_catalog/cat_f1_core_containers_law1.md) (`2/2`), [`G`](./dry_catalog/cat_g_io_cli_autogrow_tests.md) (`5/1`) | `58` |
| `native/src/c99/scar_codec_simd.c` | [`D1`](./dry_catalog/cat_d1_e8_d4_ternary_cayley_mos.md) (`0/3`) | `3` |
| `native/src/c99/scar_container.c` | [`F1`](./dry_catalog/cat_f1_core_containers_law1.md) (`0/7`) | `7` |
| `native/src/c99/scar_lean_cpu.c` | [`C1`](./dry_catalog/cat_c1_scache_core.md) (`0/1`), [`D1`](./dry_catalog/cat_d1_e8_d4_ternary_cayley_mos.md) (`0/3`) | `4` |
| `native/src/c99/scar_operator_core.c` | [`D1`](./dry_catalog/cat_d1_e8_d4_ternary_cayley_mos.md) (`0/3`) | `3` |
| `native/src/c99/scar_qw4_containers.c` | [`F2`](./dry_catalog/cat_f2_qw4_containers.md) (`0/4`) | `4` |
| `native/src/c99/scar_scientific_2d.c` | [`D2`](./dry_catalog/cat_d2_sci2d_nd_codecs.md) (`0/4`), [`F1`](./dry_catalog/cat_f1_core_containers_law1.md) (`0/8`) | `12` |
| `native/src/c99/scar_scientific_nd_zarr.c` | [`F1`](./dry_catalog/cat_f1_core_containers_law1.md) (`0/1`) | `1` |
| `native/src/c99/scar_scientific_scache_proj.c` | [`A`](./dry_catalog/cat_a_math_ieee754.md) (`0/1`), [`C1`](./dry_catalog/cat_c1_scache_core.md) (`0/2`) | `3` |
| `native/src/cli/scar_cli.c` | [`G`](./dry_catalog/cat_g_io_cli_autogrow_tests.md) (`0/1`) | `1` |
| `native/src/cli/scar_lean_main.c` | [`G`](./dry_catalog/cat_g_io_cli_autogrow_tests.md) (`0/1`) | `1` |
| `native/src/corpus/scar_corpus_ppmi.c` | [`B`](./dry_catalog/cat_b_frontend_tsallis.md) (`0/2`) | `2` |
| `native/src/cuda/scar_cuda_common.cuh` | [`A`](./dry_catalog/cat_a_math_ieee754.md) (`0/3`), [`B`](./dry_catalog/cat_b_frontend_tsallis.md) (`3/4`), [`C1`](./dry_catalog/cat_c1_scache_core.md) (`3/41`), [`D1`](./dry_catalog/cat_d1_e8_d4_ternary_cayley_mos.md) (`8/17`), [`E1`](./dry_catalog/cat_e1_cuda_common.md) (`93/131`) | `303` |
| `native/src/cuda/scar_qw4_cuda.cu` | [`E2`](./dry_catalog/cat_e2_gpu_abi_cuda_engines.md) (`0/13`) | `13` |
| `native/src/cuda/scar_scientific_cuda.cu` | [`E2`](./dry_catalog/cat_e2_gpu_abi_cuda_engines.md) (`0/20`) | `20` |
| `native/src/metal/scar_infer_shaders.metal` | [`A`](./dry_catalog/cat_a_math_ieee754.md) (`23/8`), [`E3a`](./dry_catalog/cat_e3a_metal_core.md) (`66/11`), [`E3b`](./dry_catalog/cat_e3b_metal_qw4.md) (`71/29`) | `208` |
| `native/src/metal/scar_metal_infer.mm` | [`E3a`](./dry_catalog/cat_e3a_metal_core.md) (`0/5`) | `5` |
| `native/src/metal/scar_metal_loader.h` | [`E3a`](./dry_catalog/cat_e3a_metal_core.md) (`22/0`) | `22` |
| `native/src/metal/scar_qw4_metal.mm` | [`E3b`](./dry_catalog/cat_e3b_metal_qw4.md) (`0/44`) | `44` |
| `native/src/metal/scar_scientific_metal.mm` | [`E3a`](./dry_catalog/cat_e3a_metal_core.md) (`0/18`) | `18` |
| `native/src/physics/scar_physics_io.c` | [`G`](./dry_catalog/cat_g_io_cli_autogrow_tests.md) (`0/3`) | `3` |
| `native/tests/scar_qw4_test_fixture.h` | [`F3a`](./dry_catalog/cat_f3a_qw4_engine.md) (`1/0`), [`G`](./dry_catalog/cat_g_io_cli_autogrow_tests.md) (`9/2`) | `12` |
| `native/tests/scar_test_common.h` | [`G`](./dry_catalog/cat_g_io_cli_autogrow_tests.md) (`22/5`) | `27` |
| `native/tools/scar_physics_bench.c` | [`G`](./dry_catalog/cat_g_io_cli_autogrow_tests.md) (`0/14`) | `14` |
| `native/tools/scar_qw4_convert.c` | [`F3b`](./dry_catalog/cat_f3b_qw4_agent.md) (`0/11`) | `11` |
| `native/tools/scar_qw4_tool_common.h` | [`F3b`](./dry_catalog/cat_f3b_qw4_agent.md) (`7/0`) | `7` |

---

## 3. Busca Instantânea por Símbolo

```zsh
# Localizar qualquer símbolo (Estado 1 ou Estado 2) nos shards em < 5 ms:
grep -rn '`nome_do_simbolo`' .agents/skills/scar-native-engineering/references/dry_catalog/

# Após adicionar, remover ou promover símbolos em qualquer shard, ressincronizar este índice:
zsh .agents/skills/scar-native-engineering/scripts/sync_dry_catalog_index.sh
```
