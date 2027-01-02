# Catálogo Canônico 3-Estados de Símbolos DRY (`native/`) — Índice Principal

> [!IMPORTANT]
> **Consulta Obrigatória no Passo 0b (`AGENTS.md §4.1` & `SKILL.md §5`):**
> Antes de escrever, corrigir ou otimizar qualquer constante, struct ABI, validador, redução GPU, solver, primitiva matemática ou helper em `native/`, localize o shard correspondente nas tabelas abaixo (todos os 17 shards têm `< 44 KiB` e cabem em **1 única leitura**):
> 1. **Estado 1 — Canônico Compartilhado (`>= 2` usos ativos não-comentário):** reuso **obrigatório**, **zero bypass** (jamais escreva fórmula/constante/loop manual local).
> 2. **Estado 2 — Uso Único em Header/Shader Compartilhado (`<= 1` consumidor ativo em `.h`/`.inc`/`.cuh` ou helper MSL `msl_*`/`Msl*`/`SCAR_MSL_*` em `scar_metal_common.metal.inc` / `scar_{codec,titan,qw4}_shaders.metal`):** ao surgir o **2º consumidor**, mova para o Estado 1 na mesma entrega.
> 3. **Estado 3 — Dívida DRY Aberta:** deve permanecer **`0` itens**. Validado automaticamente em [verify_native_gates.sh](../scripts/verify_native_gates.sh) (**Gate 3/5**, fail-closed + verificação de afinidade por camada `core`/`codec`/`titan`/`poc`). Após editar qualquer shard, execute `zsh .agents/skills/scar-native-engineering/scripts/sync_dry_catalog_index.sh`.
>
> **Escopo Estrito Anti-Inchaço & Afinidade por Camada (Fail-Closed no Gate 3/5):** liste **apenas** símbolos compartilháveis de headers (`native/include/{core,codec,ai/titan,ai/poc}/*.{h,inc}`, `native/src/core/cuda/scar_cuda_common.cuh`, `native/src/core/metal/{scar_metal_loader.h,scar_metal_common.metal.inc}`, `native/src/ai/poc/metal/scar_qw4_metal_priv.h`, `native/tools/poc/*.h`, `native/tests/{core,poc}/*.h`) e helpers MSL reutilizáveis em `native/src/{codec,ai/titan,ai/poc}/metal/scar_*_shaders.metal`, mantendo cada shard estritamente na sua camada (`core_*.md`, `codec_*.md`, `titan_*.md`, `poc_*.md`). **PROIBIDO** catalogar símbolos `static` privados de TUs (`.c`/`.mm`/`.cu`), entrypoints de kernel GPU (`k_*`) ou changelogs históricos nas descrições.
>
> **Regra Inviolável de GPU:** toda abstração compartilhada consiste exclusivamente em **constantes *compile-time* (`#define`/`constexpr`) e funções *inline*/*device* sem estado (`SCAR_M2E_FN`/`SCAR_HD`/`SCAR_DEV`) — ZERO variáveis globais mutáveis em VRAM**.

---

## 1. Índice Rápido por Categoria (`17` Shards · `2260` E1 + `405` E2 = `2665` Símbolos · `0` E3)

| Cat | Shard | E1 | E2 | E3 | Total | Escopo & Palavras-Chave |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `CODEC` | [`dry_catalog/codec_sci2d_nd_physics.md`](./dry_catalog/codec_sci2d_nd_physics.md) | `91` | `17` | `0` | `108` | Codec (Paper 1/1b) — `scar_scientific_codec.h`, `scar_physics_lab.h` & `scar_codec_shaders.metal` |
| `CORE5` | [`dry_catalog/core_containers_io_cli.md`](./dry_catalog/core_containers_io_cli.md) | `238` | `16` | `0` | `254` | Core — Containers `mmap`/Lei 1, `.uscar v2`, `.stel`, I/O Atômico `O_EXCL`, `scar_cli_args.h` & `scar_test_common.h` |
| `CORE7` | [`dry_catalog/core_cuda_math_e8_uvv.md`](./dry_catalog/core_cuda_math_e8_uvv.md) | `86` | `122` | `0` | `208` | Core CUDA — `scar_cuda_common.cuh` (IEEE-754 `2^E`, `E8`, `FWHT-64`, `Dekker-WMMA`, `MGS2`, `UVV`, `Cayley`, `MoS`) |
| `CORE8` | [`dry_catalog/core_cuda_scache_wy_rrr.md`](./dry_catalog/core_cuda_scache_wy_rrr.md) | `23` | `68` | `0` | `91` | Core CUDA — `scar_cuda_common.cuh` (`SCache`, `Chunkwise WY`, `Biorth`, `RRR`, `Tsallis-1.5`, Reduções `.shared`) |
| `CORE4` | [`dry_catalog/core_e8_d4_ternary_cayley.md`](./dry_catalog/core_e8_d4_ternary_cayley.md) | `162` | `28` | `0` | `190` | Core — `Gosset E8/E8H`, `D4 VQ4`, `FWHT-64`, Ternário $C^1$ `2-bit`, `UVV`, `Cayley`, `MoS` & `Point3D` |
| `CORE2` | [`dry_catalog/core_frontend_tsallis.md`](./dry_catalog/core_frontend_tsallis.md) | `175` | `15` | `0` | `190` | Core — `ByteShockFrontEnd`, `F2 CSR`, `Tsallis-1.5` $L_{\text{FY}}$, `Gate G0/S1/S2` & `SC2DSCAR` Core |
| `CORE6` | [`dry_catalog/core_gpu_abi_metal.md`](./dry_catalog/core_gpu_abi_metal.md) | `92` | `4` | `0` | `96` | Core — `scar_gpu_abi_structs.inc`, `scar_metal_loader.h` & `scar_metal_common.metal.inc` |
| `CORE1` | [`dry_catalog/core_math_ieee754.md`](./dry_catalog/core_math_ieee754.md) | `157` | `19` | `0` | `176` | Core — IEEE-754, `2^E` Sterbenz–Dekker, Normas, `0-ULP`, Cholesky/Jacobi & `Ruiz` |
| `CORE3` | [`dry_catalog/core_scache_biorth.md`](./dry_catalog/core_scache_biorth.md) | `144` | `32` | `0` | `176` | Core — `SCache` $\mathcal{O}(1)$, `Chunkwise WY`, `Biorthogonal`, `Behrens–Scharf`, `GoldenSlice` & `Ghost-Jump` |
| `POC7` | [`dry_catalog/poc_qw4_agent_tools.md`](./dry_catalog/poc_qw4_agent_tools.md) | `140` | `5` | `0` | `145` | PoC Qwen4 (Paper 2b) — `scar_qw4_agent.h` & `scar_qw4_tool_common.h` |
| `POC2` | [`dry_catalog/poc_qw4_containers_abi.md`](./dry_catalog/poc_qw4_containers_abi.md) | `229` | `10` | `0` | `239` | PoC Qwen4 (Paper 2b) — `scar_qw4_containers.h`, `scar_qw4_gpu_abi.inc` & `scar_qw4_math.inc` (SLAB/SGM/M2) |
| `POC3` | [`dry_catalog/poc_qw4_engine_agent_tools.md`](./dry_catalog/poc_qw4_engine_agent_tools.md) | `124` | `1` | `0` | `125` | PoC Qwen4 (Paper 2b) — `scar_qw4_engine.h` |
| `POC4` | [`dry_catalog/poc_qw4_internal_metal_fix.md`](./dry_catalog/poc_qw4_internal_metal_fix.md) | `100` | `6` | `0` | `106` | PoC Qwen4 (Paper 2b) — `scar_qw4_internal.h` & `scar_qw4_math.inc` (GPU ABI) |
| `POC1` | [`dry_catalog/poc_qw4_math_scache.md`](./dry_catalog/poc_qw4_math_scache.md) | `229` | `21` | `0` | `250` | PoC Qwen4 (Paper 2b) — `scar_qw4_math.inc` (`SCache MH`, `ScarRingBank`, `Biorth`, Exp 5 & 2^E Math) |
| `POC5` | [`dry_catalog/poc_qw4_metal_priv_fix.md`](./dry_catalog/poc_qw4_metal_priv_fix.md) | `64` | `9` | `0` | `73` | PoC Qwen4 (Paper 2b) — `scar_qw4_metal_priv.h` & `scar_qw4_test_fixture.h` |
| `POC6` | [`dry_catalog/poc_qw4_metal_shaders.md`](./dry_catalog/poc_qw4_metal_shaders.md) | `129` | `13` | `0` | `142` | PoC Qwen4 (Paper 2b) — `scar_qw4_shaders.metal` (Metal MSL Helpers) |
| `TITAN` | [`dry_catalog/titan_layout_cli_metal.md`](./dry_catalog/titan_layout_cli_metal.md) | `77` | `19` | `0` | `96` | Titan (Paper 2a) — `scar_model_layout.h` (`SCARFD10`, `HEAD_SCALARS`, CLI Treino) & `scar_titan_shaders.metal` |
| **Total** | **`17` shards em `./dry_catalog/`** | **`2260`** | **`405`** | **`0`** | **`2665`** | Todos `< 44 KiB` (leitura em 1 passo) |

---

## 2. Índice Reverso por Arquivo-Fonte (`native/...` → Shard)

Ao editar qualquer arquivo em `native/`, abra diretamente o(s) shard(s) listado(s) abaixo:

| Arquivo-Fonte em `native/` | Shards (contagem `E1/E2`) | Total |
| :--- | :--- | :---: |
| `native/include/ai/poc/scar_qw4_agent.h` | [`POC7`](./dry_catalog/poc_qw4_agent_tools.md) (`112/4`) | `116` |
| `native/include/ai/poc/scar_qw4_containers.h` | [`POC2`](./dry_catalog/poc_qw4_containers_abi.md) (`107/1`) | `108` |
| `native/include/ai/poc/scar_qw4_engine.h` | [`POC3`](./dry_catalog/poc_qw4_engine_agent_tools.md) (`124/1`) | `125` |
| `native/include/ai/poc/scar_qw4_gpu_abi.inc` | [`POC2`](./dry_catalog/poc_qw4_containers_abi.md) (`10/0`) | `10` |
| `native/include/ai/poc/scar_qw4_internal.h` | [`POC4`](./dry_catalog/poc_qw4_internal_metal_fix.md) (`75/2`) | `77` |
| `native/include/ai/poc/scar_qw4_math.inc` | [`POC2`](./dry_catalog/poc_qw4_containers_abi.md) (`112/9`), [`POC4`](./dry_catalog/poc_qw4_internal_metal_fix.md) (`25/4`), [`POC1`](./dry_catalog/poc_qw4_math_scache.md) (`229/21`) | `400` |
| `native/include/ai/titan/scar_model_layout.h` | [`TITAN`](./dry_catalog/titan_layout_cli_metal.md) (`48/14`) | `62` |
| `native/include/codec/scar_physics_lab.h` | [`CODEC`](./dry_catalog/codec_sci2d_nd_physics.md) (`9/0`) | `9` |
| `native/include/codec/scar_scientific_codec.h` | [`CODEC`](./dry_catalog/codec_sci2d_nd_physics.md) (`52/6`) | `58` |
| `native/include/core/scar_api.h` | [`CORE5`](./dry_catalog/core_containers_io_cli.md) (`14/6`), [`CORE4`](./dry_catalog/core_e8_d4_ternary_cayley.md) (`2/0`), [`CORE3`](./dry_catalog/core_scache_biorth.md) (`3/0`) | `25` |
| `native/include/core/scar_cli_args.h` | [`CORE5`](./dry_catalog/core_containers_io_cli.md) (`9/2`) | `11` |
| `native/include/core/scar_codec_internal.h` | [`CORE5`](./dry_catalog/core_containers_io_cli.md) (`104/2`), [`CORE4`](./dry_catalog/core_e8_d4_ternary_cayley.md) (`12/0`), [`CORE2`](./dry_catalog/core_frontend_tsallis.md) (`18/0`), [`CORE1`](./dry_catalog/core_math_ieee754.md) (`2/0`), [`CORE3`](./dry_catalog/core_scache_biorth.md) (`1/0`) | `139` |
| `native/include/core/scar_containers.h` | [`CORE5`](./dry_catalog/core_containers_io_cli.md) (`25/0`) | `25` |
| `native/include/core/scar_gpu_abi_structs.inc` | [`CORE6`](./dry_catalog/core_gpu_abi_metal.md) (`27/0`) | `27` |
| `native/include/core/scar_math_2e.h` | [`CORE5`](./dry_catalog/core_containers_io_cli.md) (`6/0`), [`CORE4`](./dry_catalog/core_e8_d4_ternary_cayley.md) (`25/11`), [`CORE2`](./dry_catalog/core_frontend_tsallis.md) (`23/3`), [`CORE1`](./dry_catalog/core_math_ieee754.md) (`45/4`), [`CORE3`](./dry_catalog/core_scache_biorth.md) (`4/12`) | `133` |
| `native/include/core/scar_math_2e_core.inc` | [`CORE5`](./dry_catalog/core_containers_io_cli.md) (`35/1`), [`CORE4`](./dry_catalog/core_e8_d4_ternary_cayley.md) (`102/17`), [`CORE2`](./dry_catalog/core_frontend_tsallis.md) (`128/12`), [`CORE1`](./dry_catalog/core_math_ieee754.md) (`100/15`), [`CORE3`](./dry_catalog/core_scache_biorth.md) (`127/20`) | `557` |
| `native/include/core/scar_operator_core.h` | [`CORE5`](./dry_catalog/core_containers_io_cli.md) (`22/0`), [`CORE4`](./dry_catalog/core_e8_d4_ternary_cayley.md) (`21/0`), [`CORE2`](./dry_catalog/core_frontend_tsallis.md) (`6/0`), [`CORE1`](./dry_catalog/core_math_ieee754.md) (`10/0`), [`CORE3`](./dry_catalog/core_scache_biorth.md) (`9/0`) | `68` |
| `native/src/ai/poc/metal/scar_qw4_metal_priv.h` | [`POC5`](./dry_catalog/poc_qw4_metal_priv_fix.md) (`42/9`) | `51` |
| `native/src/ai/poc/metal/scar_qw4_shaders.metal` | [`POC6`](./dry_catalog/poc_qw4_metal_shaders.md) (`129/13`) | `142` |
| `native/src/ai/titan/metal/scar_titan_shaders.metal` | [`TITAN`](./dry_catalog/titan_layout_cli_metal.md) (`29/5`) | `34` |
| `native/src/codec/metal/scar_codec_shaders.metal` | [`CODEC`](./dry_catalog/codec_sci2d_nd_physics.md) (`30/11`) | `41` |
| `native/src/core/cuda/scar_cuda_common.cuh` | [`CORE7`](./dry_catalog/core_cuda_math_e8_uvv.md) (`86/122`), [`CORE8`](./dry_catalog/core_cuda_scache_wy_rrr.md) (`23/68`) | `299` |
| `native/src/core/metal/scar_metal_common.metal.inc` | [`CORE6`](./dry_catalog/core_gpu_abi_metal.md) (`34/3`) | `37` |
| `native/src/core/metal/scar_metal_loader.h` | [`CORE6`](./dry_catalog/core_gpu_abi_metal.md) (`31/1`) | `32` |
| `native/tests/core/scar_test_common.h` | [`CORE5`](./dry_catalog/core_containers_io_cli.md) (`23/5`) | `28` |
| `native/tests/poc/scar_qw4_test_fixture.h` | [`POC5`](./dry_catalog/poc_qw4_metal_priv_fix.md) (`22/0`) | `22` |
| `native/tools/poc/scar_qw4_tool_common.h` | [`POC7`](./dry_catalog/poc_qw4_agent_tools.md) (`28/1`) | `29` |

---

## 3. Busca Instantânea por Símbolo

```zsh
# Localizar qualquer símbolo (Estado 1 ou Estado 2) nos shards em < 5 ms:
grep -rn '`nome_do_simbolo`' .agents/skills/scar-native-engineering/references/dry_catalog/

# Após adicionar, remover ou promover símbolos em qualquer shard, ressincronizar este índice:
zsh .agents/skills/scar-native-engineering/scripts/sync_dry_catalog_index.sh
```
