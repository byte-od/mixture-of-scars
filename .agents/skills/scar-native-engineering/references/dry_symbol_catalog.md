# Catálogo Canônico 3-Estados de Símbolos DRY (`native/`) — Índice Principal

> [!IMPORTANT]
> **Consulta Obrigatória no Passo 0b (`AGENTS.md §4.1` & `SKILL.md §5`):**
> Antes de escrever, corrigir ou otimizar qualquer constante, struct ABI, validador, redução GPU, solver, primitiva matemática ou helper em `native/`, localize o shard correspondente nas tabelas abaixo (todos os 13 shards têm `< 44 KiB` e cabem em **1 única leitura**):
> 1. **Estado 1 — Canônico Compartilhado (`>= 2` usos ativos não-comentário):** reuso **obrigatório**, **zero bypass** (jamais escreva fórmula/constante/loop manual local).
> 2. **Estado 2 — Uso Único em Header/Shader Compartilhado (`<= 1` consumidor ativo em `.h`/`.inc`/`.cuh` ou helper MSL `msl_*`/`Msl*`/`SCAR_MSL_*` em `scar_{metal_common.metal.inc,{codec,titan,qw4}_shaders.metal}`):** ao surgir o **2º consumidor**, mova para o Estado 1 na mesma entrega.
> 3. **Estado 3 — Dívida DRY Aberta:** deve permanecer **`0` itens**. Validado automaticamente em [verify_native_gates.sh](../scripts/verify_native_gates.sh) (**Gate 3/5**, fail-closed). Após editar qualquer shard, execute `zsh .agents/skills/scar-native-engineering/scripts/sync_dry_catalog_index.sh`.
>
> **Escopo Estrito Anti-Inchaço (Fail-Closed no Gate 3/5):** liste **apenas** símbolos compartilháveis de headers (`native/include/*.{h,inc}`, `native/src/cuda/scar_cuda_common.cuh`, `native/src/metal/scar_metal_loader.h`, `native/src/metal/scar_metal_common.metal.inc`, `native/tools/*.h`, `native/tests/*.h`) e helpers MSL reutilizáveis em `native/src/metal/scar_{codec,titan,qw4}_shaders.metal`. **PROIBIDO** catalogar símbolos `static` privados de TUs (`.c`/`.mm`/`.cu`), entrypoints de kernel GPU (`k_*`) ou changelogs históricos de waves/gates/arquivos consumidores nas descrições.
>
> **Regra Inviolável de GPU:** toda abstração compartilhada consiste exclusivamente em **constantes *compile-time* (`#define`/`constexpr`) e funções *inline*/*device* sem estado (`SCAR_M2E_FN`/`SCAR_HD`/`SCAR_DEV`) — ZERO variáveis globais mutáveis em VRAM**.

---

## 1. Índice Rápido por Categoria (`13` Shards · `2020` E1 + `383` E2 = `2403` Símbolos · `0` E3)

| Cat | Shard | E1 | E2 | E3 | Total | Escopo & Palavras-Chave |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `A` | [`dry_catalog/cat_a_math_ieee754.md`](./dry_catalog/cat_a_math_ieee754.md) | `194` | `31` | `0` | `225` | IEEE-754, `2^E` Sterbenz–Dekker, normas, conversores `0-ULP`, `SZR6` dtypes, Cholesky/Jacobi, `Ruiz` |
| `B` | [`dry_catalog/cat_b_frontend_tsallis.md`](./dry_catalog/cat_b_frontend_tsallis.md) | `79` | `17` | `0` | `96` | `ByteShockFrontEnd`, ondas/lags, `F2 CSR`, `HEAD_SCALARS`, `Tsallis-1.5` $L_{\text{FY}}$, `Gate G0/S1/S2` |
| `C1` | [`dry_catalog/cat_c1_scache_core.md`](./dry_catalog/cat_c1_scache_core.md) | `99` | `66` | `0` | `165` | `SCache` $\mathcal{O}(1)$ Core, `Chunkwise WY`, `Biorthogonal`, `Behrens–Scharf`, `GoldenSlice`, `Ghost-Jump` |
| `C2` | [`dry_catalog/cat_c2_qw4_scache_ring_biorth.md`](./dry_catalog/cat_c2_qw4_scache_ring_biorth.md) | `240` | `24` | `0` | `264` | `SCache MH` BiorthogonalDualWheel, `knorm`, `ScarRingBank`, `d_sc_meta`, `MasterCtrlRing` Cauchy–Schwarz |
| `D1` | [`dry_catalog/cat_d1_e8_d4_ternary_cayley_mos.md`](./dry_catalog/cat_d1_e8_d4_ternary_cayley_mos.md) | `188` | `59` | `0` | `247` | `Gosset E8`, `D4 VQ4`, `FWHT-64`, ternário $C^1$ `2-bit`, `UVV(8,16)`, `Cayley`, `MoS`, `PointScarFlow 3D` |
| `D2` | [`dry_catalog/cat_d2_sci2d_nd_codecs.md`](./dry_catalog/cat_d2_sci2d_nd_codecs.md) | `142` | `7` | `0` | `149` | `SC2DSCAR v2/v3`, `SCARNDv1`, `SZR6 v2`, `BLOCK_MEAN_F16`, `Ruiz` bilateral, GPU encode/decode/gather |
| `E1` | [`dry_catalog/cat_e1_cuda_common.md`](./dry_catalog/cat_e1_cuda_common.md) | `95` | `125` | `0` | `220` | `scar_cuda_common.cuh`, `Dekker-WMMA`, `MGS2`, `sd_red` `.shared`, `FWHT-64`, `WY`/`SCache` device helpers |
| `E2` | [`dry_catalog/cat_e2_gpu_abi_cuda_engines.md`](./dry_catalog/cat_e2_gpu_abi_cuda_engines.md) | `89` | `4` | `0` | `93` | `scar_gpu_abi_structs.inc`, ABI de kernels GPU, motores `CUDA` (`scar_qw4_cuda`, `scar_b2b`) |
| `E3` | [`dry_catalog/cat_e3_metal_shaders_and_loader.md`](./dry_catalog/cat_e3_metal_shaders_and_loader.md) | `175` | `19` | `0` | `194` | `scar_metal_loader.h` & helpers MSL (`MslDdExp`, `half4` E8, `simdgroup_matrix`, `SCache MH`, `DeltaNet`) |
| `F1` | [`dry_catalog/cat_f1_core_containers_law1.md`](./dry_catalog/cat_f1_core_containers_law1.md) | `121` | `8` | `0` | `129` | Containers Core `mmap`, Lei 1, `.scar v6`, `SCARFD10`, `.uscar v2`, `.stel`, `.scarshard`, `SZR6` |
| `F2` | [`dry_catalog/cat_f2_qw4_containers.md`](./dry_catalog/cat_f2_qw4_containers.md) | `205` | `8` | `0` | `213` | `SCARQW41`, `SCARENG1` (`ScarEngramReader`), `SCARBPE1`, `SCARQW4S v1/v2`, `SCARQW4P v1/v2/v3`, `SCARQW4C`, `SGM` |
| `F3` | [`dry_catalog/cat_f3_qw4_engine_and_agent.md`](./dry_catalog/cat_f3_qw4_engine_and_agent.md) | `235` | `6` | `0` | `241` | `scar_qw4_engine.h`, `scar_qw4_internal.h`, `scar_qw4_agent.h`, `scar_qw4_tool_common.h`, `PrefixCache`, `TokenDrafter`, ChatML |
| `G` | [`dry_catalog/cat_g_io_cli_autogrow_tests.md`](./dry_catalog/cat_g_io_cli_autogrow_tests.md) | `158` | `9` | `0` | `167` | I/O atômico `O_EXCL`, `scar_paths_may_alias`, alinhamento `64B`, overflow-safe, `scar_cli_args.h`, `Auto-Grow`, `scar_test_common.h` |
| **Total** | **`13` shards em `./dry_catalog/`** | **`2020`** | **`383`** | **`0`** | **`2403`** | Todos `< 44 KiB` (leitura em 1 passo) |

---

## 2. Índice Reverso por Arquivo-Fonte (`native/...` → Shard)

Ao editar qualquer arquivo em `native/`, abra diretamente o(s) shard(s) listado(s) abaixo:

| Arquivo-Fonte em `native/` | Shards (contagem `E1/E2`) | Total |
| :--- | :--- | :---: |
| `native/include/scar_api.h` | [`C1`](./dry_catalog/cat_c1_scache_core.md) (`1/0`), [`C2`](./dry_catalog/cat_c2_qw4_scache_ring_biorth.md) (`2/0`), [`D1`](./dry_catalog/cat_d1_e8_d4_ternary_cayley_mos.md) (`2/0`), [`E3`](./dry_catalog/cat_e3_metal_shaders_and_loader.md) (`2/0`), [`F1`](./dry_catalog/cat_f1_core_containers_law1.md) (`8/6`), [`G`](./dry_catalog/cat_g_io_cli_autogrow_tests.md) (`3/0`) | `24` |
| `native/include/scar_cli_args.h` | [`G`](./dry_catalog/cat_g_io_cli_autogrow_tests.md) (`15/2`) | `17` |
| `native/include/scar_codec_internal.h` | [`A`](./dry_catalog/cat_a_math_ieee754.md) (`2/0`), [`B`](./dry_catalog/cat_b_frontend_tsallis.md) (`4/0`), [`C1`](./dry_catalog/cat_c1_scache_core.md) (`1/0`), [`D1`](./dry_catalog/cat_d1_e8_d4_ternary_cayley_mos.md) (`11/0`), [`D2`](./dry_catalog/cat_d2_sci2d_nd_codecs.md) (`14/0`), [`F1`](./dry_catalog/cat_f1_core_containers_law1.md) (`23/0`), [`F2`](./dry_catalog/cat_f2_qw4_containers.md) (`3/1`), [`G`](./dry_catalog/cat_g_io_cli_autogrow_tests.md) (`74/1`) | `134` |
| `native/include/scar_containers.h` | [`F1`](./dry_catalog/cat_f1_core_containers_law1.md) (`18/0`), [`G`](./dry_catalog/cat_g_io_cli_autogrow_tests.md) (`7/0`) | `25` |
| `native/include/scar_gpu_abi_structs.inc` | [`E2`](./dry_catalog/cat_e2_gpu_abi_cuda_engines.md) (`27/0`) | `27` |
| `native/include/scar_math_2e.h` | [`A`](./dry_catalog/cat_a_math_ieee754.md) (`45/4`), [`B`](./dry_catalog/cat_b_frontend_tsallis.md) (`17/3`), [`C1`](./dry_catalog/cat_c1_scache_core.md) (`3/12`), [`D1`](./dry_catalog/cat_d1_e8_d4_ternary_cayley_mos.md) (`19/9`), [`D2`](./dry_catalog/cat_d2_sci2d_nd_codecs.md) (`5/0`), [`F1`](./dry_catalog/cat_f1_core_containers_law1.md) (`5/0`) | `122` |
| `native/include/scar_math_2e_core.inc` | [`A`](./dry_catalog/cat_a_math_ieee754.md) (`91/14`), [`B`](./dry_catalog/cat_b_frontend_tsallis.md) (`49/9`), [`C1`](./dry_catalog/cat_c1_scache_core.md) (`74/13`), [`C2`](./dry_catalog/cat_c2_qw4_scache_ring_biorth.md) (`38/7`), [`D1`](./dry_catalog/cat_d1_e8_d4_ternary_cayley_mos.md) (`100/17`), [`D2`](./dry_catalog/cat_d2_sci2d_nd_codecs.md) (`78/3`), [`F1`](./dry_catalog/cat_f1_core_containers_law1.md) (`34/1`), [`F2`](./dry_catalog/cat_f2_qw4_containers.md) (`1/0`) | `529` |
| `native/include/scar_model_layout.h` | [`B`](./dry_catalog/cat_b_frontend_tsallis.md) (`4/1`), [`C1`](./dry_catalog/cat_c1_scache_core.md) (`4/0`), [`D1`](./dry_catalog/cat_d1_e8_d4_ternary_cayley_mos.md) (`28/15`), [`F1`](./dry_catalog/cat_f1_core_containers_law1.md) (`15/0`), [`G`](./dry_catalog/cat_g_io_cli_autogrow_tests.md) (`1/0`) | `68` |
| `native/include/scar_operator_core.h` | [`A`](./dry_catalog/cat_a_math_ieee754.md) (`10/0`), [`B`](./dry_catalog/cat_b_frontend_tsallis.md) (`2/0`), [`C1`](./dry_catalog/cat_c1_scache_core.md) (`9/0`), [`D1`](./dry_catalog/cat_d1_e8_d4_ternary_cayley_mos.md) (`20/1`), [`D2`](./dry_catalog/cat_d2_sci2d_nd_codecs.md) (`4/0`), [`F1`](./dry_catalog/cat_f1_core_containers_law1.md) (`15/0`), [`G`](./dry_catalog/cat_g_io_cli_autogrow_tests.md) (`7/0`) | `68` |
| `native/include/scar_physics_lab.h` | [`G`](./dry_catalog/cat_g_io_cli_autogrow_tests.md) (`7/0`) | `7` |
| `native/include/scar_qw4_agent.h` | [`E2`](./dry_catalog/cat_e2_gpu_abi_cuda_engines.md) (`1/0`), [`F3`](./dry_catalog/cat_f3_qw4_engine_and_agent.md) (`86/3`) | `90` |
| `native/include/scar_qw4_containers.h` | [`C2`](./dry_catalog/cat_c2_qw4_scache_ring_biorth.md) (`1/0`), [`F2`](./dry_catalog/cat_f2_qw4_containers.md) (`104/1`) | `106` |
| `native/include/scar_qw4_engine.h` | [`C2`](./dry_catalog/cat_c2_qw4_scache_ring_biorth.md) (`3/0`), [`E2`](./dry_catalog/cat_e2_gpu_abi_cuda_engines.md) (`29/0`), [`E3`](./dry_catalog/cat_e3_metal_shaders_and_loader.md) (`1/0`), [`F3`](./dry_catalog/cat_f3_qw4_engine_and_agent.md) (`91/1`) | `125` |
| `native/include/scar_qw4_gpu_abi.inc` | [`C2`](./dry_catalog/cat_c2_qw4_scache_ring_biorth.md) (`1/0`), [`E2`](./dry_catalog/cat_e2_gpu_abi_cuda_engines.md) (`9/0`) | `10` |
| `native/include/scar_qw4_internal.h` | [`C2`](./dry_catalog/cat_c2_qw4_scache_ring_biorth.md) (`1/0`), [`E2`](./dry_catalog/cat_e2_gpu_abi_cuda_engines.md) (`1/0`), [`E3`](./dry_catalog/cat_e3_metal_shaders_and_loader.md) (`1/0`), [`F2`](./dry_catalog/cat_f2_qw4_containers.md) (`19/0`), [`F3`](./dry_catalog/cat_f3_qw4_engine_and_agent.md) (`43/2`) | `67` |
| `native/include/scar_qw4_math.inc` | [`A`](./dry_catalog/cat_a_math_ieee754.md) (`23/2`), [`C2`](./dry_catalog/cat_c2_qw4_scache_ring_biorth.md) (`194/17`), [`D2`](./dry_catalog/cat_d2_sci2d_nd_codecs.md) (`2/0`), [`E2`](./dry_catalog/cat_e2_gpu_abi_cuda_engines.md) (`21/4`), [`F2`](./dry_catalog/cat_f2_qw4_containers.md) (`78/6`), [`F3`](./dry_catalog/cat_f3_qw4_engine_and_agent.md) (`4/0`) | `351` |
| `native/include/scar_scientific_codec.h` | [`C1`](./dry_catalog/cat_c1_scache_core.md) (`4/0`), [`D2`](./dry_catalog/cat_d2_sci2d_nd_codecs.md) (`39/4`), [`E2`](./dry_catalog/cat_e2_gpu_abi_cuda_engines.md) (`1/0`), [`F1`](./dry_catalog/cat_f1_core_containers_law1.md) (`3/1`), [`G`](./dry_catalog/cat_g_io_cli_autogrow_tests.md) (`5/1`) | `58` |
| `native/src/cuda/scar_cuda_common.cuh` | [`A`](./dry_catalog/cat_a_math_ieee754.md) (`0/3`), [`B`](./dry_catalog/cat_b_frontend_tsallis.md) (`3/4`), [`C1`](./dry_catalog/cat_c1_scache_core.md) (`3/41`), [`D1`](./dry_catalog/cat_d1_e8_d4_ternary_cayley_mos.md) (`8/17`), [`E1`](./dry_catalog/cat_e1_cuda_common.md) (`95/125`) | `299` |
| `native/src/metal/scar_codec_shaders.metal` | [`A`](./dry_catalog/cat_a_math_ieee754.md) (`14/7`), [`E3`](./dry_catalog/cat_e3_metal_shaders_and_loader.md) (`16/4`) | `41` |
| `native/src/metal/scar_metal_common.metal.inc` | [`A`](./dry_catalog/cat_a_math_ieee754.md) (`9/1`), [`E3`](./dry_catalog/cat_e3_metal_shaders_and_loader.md) (`22/2`) | `34` |
| `native/src/metal/scar_metal_loader.h` | [`E3`](./dry_catalog/cat_e3_metal_shaders_and_loader.md) (`24/1`) | `25` |
| `native/src/metal/scar_qw4_shaders.metal` | [`E3`](./dry_catalog/cat_e3_metal_shaders_and_loader.md) (`80/7`) | `87` |
| `native/src/metal/scar_titan_shaders.metal` | [`E3`](./dry_catalog/cat_e3_metal_shaders_and_loader.md) (`29/5`) | `34` |
| `native/tests/scar_qw4_test_fixture.h` | [`F3`](./dry_catalog/cat_f3_qw4_engine_and_agent.md) (`1/0`), [`G`](./dry_catalog/cat_g_io_cli_autogrow_tests.md) (`17/0`) | `18` |
| `native/tests/scar_test_common.h` | [`G`](./dry_catalog/cat_g_io_cli_autogrow_tests.md) (`22/5`) | `27` |
| `native/tools/scar_qw4_tool_common.h` | [`F3`](./dry_catalog/cat_f3_qw4_engine_and_agent.md) (`10/0`) | `10` |

---

## 3. Busca Instantânea por Símbolo

```zsh
# Localizar qualquer símbolo (Estado 1 ou Estado 2) nos shards em < 5 ms:
grep -rn '`nome_do_simbolo`' .agents/skills/scar-native-engineering/references/dry_catalog/

# Após adicionar, remover ou promover símbolos em qualquer shard, ressincronizar este índice:
zsh .agents/skills/scar-native-engineering/scripts/sync_dry_catalog_index.sh
```
