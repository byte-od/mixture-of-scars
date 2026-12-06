---
name: system-one-architecture
description: >-
  Guia arquitetural soberano da stack nativa proprietária em `native/` (Mixture of Scars MoS,
  Scar-Cache SCache O(1), ScarField v9, USCARv2, Tri-Compass + GoldenSlice, Frontier Scouts,
  Gosset E8, Cicatrizes Ternárias C^1 2-bit e PointScarFlow 3D). Use OBRIGATORIAMENTE junto
  com `scar-native-engineering` ao projetar, implementar, refatorar ou auditar `native/`.
---

# Arquitetura Soberana Nativa (`native/`): `ScarField`, `MoS` & `SCache`

> [!CRITICAL]
> **MANDATO INVIOLÁVEL — 100% `native/`, ZERO FACHADAS, ZERO LEGADO PYTHON/PYTORCH:**
> Todo o ecossistema opera exclusivamente sobre a stack nativa soberana em **`native/`** (`C99/C11 SIMD`, `Apple Metal/MSL Zero-Copy` e `NVIDIA CUDA 80GB C++20/PTX/WMMA`), regida por `AGENTS.md`.
> Sempre que for escrever, editar ou auditar qualquer arquivo em `native/`, carregue **também** a skill operacional `scar-native-engineering` (`.agents/skills/scar-native-engineering/SKILL.md`), que contém a matriz obrigatória de propagação entre camadas e o script automatizado de validação.

---

## 1. Divisão Soberana das 4 Camadas Nativas (`native/`)

| Camada | Diretórios em `native/` | Papel Soberano |
| :--- | :--- | :--- |
| **1. `libscar_titan_cuda`** | `src/cuda/` (`*.cu`, `scar_cuda_common.cuh`) | **Treino 100% em `NVIDIA CUDA 80GB` (`@no_grad` analítico reversível)** + inferência `CUDA` cristalizada (auto-crescimento `Scar Lean -> Titan`, `UVV(8,16)`, cura `ATLS`, drenagem online `RRR -> .uscar v2`, `Frontier Scouts`). |
| **2. `libscar_metal_infer`** | `src/metal/` (`scar_infer_shaders.metal`, `scar_metal_infer.mm`) | **Inferência Zero-Copy em Apple Silicon (`Apple Metal`)** via `MTLBuffer bytesNoCopy` direto sobre `.sfield.scar v9` e `.uscar v2` (`< 1.5 GiB`, despacho indireto em GPU). |
| **3. `libscar_codec`** | `src/c99/`, `include/` | Aritmética IEEE-754 `2^E` de Sterbenz–Dekker, cristal `Gosset E8` (`1.000 bpw`), containers binários `64B-aligned` + `CRC32` + `mmap` (`.scar v6`, `.sfield.scar v9`, `.uscar v2`, `.stel`, `SZR6` Zarr v3), promoção geodésica isométrica 7-eixos e referência/validador C99. |
| **4. `libscar_corpus`** | `src/corpus/` (`scar_corpus_ppmi.c`) | Empacotador/amostrador `mmap` `.scarshard` (`2K..32K+` bytes UTF-8), semente espectral bipartida `PPMI-1.5` (`Jacobi-SVD` sem `log()`) e autômato de sufixos linear $\mathcal{O}(N)$. |

> **Nota sobre Paridade:** Não é exigida paridade FMA bit-a-bit entre CPU, GPU CUDA e Apple Metal (`AGENTS.md §3`). O treino pesado ocorre 100% em `CUDA 80GB` e a inferência ocorre em `Apple Metal` e `GPU CUDA` sobre os cristais exportados sem deriva estrutural.

---

## 2. Pipeline Físico End-to-End (Zero-Tokenizador, Zero-Autograd, $\mathcal{O}(1)$ Memória)

1. **`ByteShockFrontEnd` + Sensor Reflexo `Tsallis-1.5` + Compactação `CSR` `F2` (`T -> T_pulsos`):**
   - Bytes UTF-8 brutos alimentam ondas esféricas multi-escala (`lags = {0,1,2,3,5,8,13}` ponderados por `HEAD_SCALARS[6..12]`), harmônicos de repetição (`rep1..rep3`) e `morpheme_span` mascarado por delimitadores (`% V` na indexação de polos para qualquer `vocab_size`).
   - O sensor reflexo (`REFLEX_POLES`, temperatura `HEAD_SCALARS[5]`) calcula surpresa causal esparsa via `Tsallis-1.5` (`Entmax-1.5`), fechada por filtro FIR (`0.80`) e particionada fisicamente via prefix-sum `CSR` em pulsos conceituais compactados `[T_pulsos, D]`.
   - `GoldenSlice` obrigatório (`SCAR_LID_GOLDEN_U_LANG`, `[8, d_world]`): projeta $h_w \leftarrow \text{unit}_{2^E}(h_w - U_{\text{lang}}^T U_{\text{lang}} h_w)$, separando ortogonalmente idioma superficial e memória semântica.
2. **Barramento Associativo `SCache` Estritamente $\mathcal{O}(1)$ (`ScarBusStateO1`, `delta_bytes == 0`):**
   - `BUS_QKV_E8` gera `(q, k, v, beta)`, limpos pelo projetor oblíquo de `Behrens–Scharf` (`SCAR_LID_BEHRENS_SCHARF`) e ligados causalmente a `k_prev`.
   - `Chunkwise WY` varre `w_fast [B, G, d_sub, d_key]` em tamanho fixo constante em $T$, combinado com `SlidingRing`, `BiorthogonalDualWheel` (polos duais em cache), consulta $\mathcal{O}(1)$ em 2 níveis a cartuchos `.uscar v2` e `Tri-Compass` (`h_w - h_origin`, `h_w - h_prev`), fechando com saturação preservadora de zero $v / \sqrt{1 + \|v\|_2^2}$.
   - Sob sobrecarga espectral (`rho > rrr_rho_thresh`), `w_fast` drena online via regressão de posto reduzido (`RRR` primal Cholesky ou dual Woodbury + `Jacobi-SVD`) para `.uscar v2`.
3. **Escalonamento `Gate G0 / S1 / S2`, Fluxo Simplético `Cayley–Woodbury` & `MoS` Agrupado `2-bit`:**
   - Pulsos com `surprise < s1_g0_theta` seguem `Gate G0` (`0` GEMMs de macro-ciclo); `S1` executa apenas o ciclo `m = 0`; `S2` executa todos os `m = 0 .. num_cycles - 1` via despacho indireto na GPU.
   - Cada macro-ciclo compõe geradores base `Gosset E8 + 2-bit Ternary` com os `top_k` especialistas ativos `MoS` (filtrados por calota esférica $C^1$ com `0.0` vazamento fora do cone) e aplica integração simplética ortogonal na hipersfera via complemento de Schur `2x2` + tiling de Strang (`r_tile <= 16`, suportando `r_tot` arbitrário `> 16` com inversão exata em `-dt`).
4. **Readout `SphericalCapSimplexHead`, `cap_gain` (`m_8`), Vácuo `0x00` & `Ghost-Jump`:**
   - Combina âncoras de forma, mundo e bus (`HEAD_SCALARS[0..2]`), modula a temperatura efetiva $T_{\text{eff}} = T_0 / (1 + \text{clamp}(\text{cap\_gain}, 0, 4) / (1 + 6 m_8))$ usando `HEAD_SCALARS[3..4]`, projeta probabilidades esparsas exatas via `Tsallis-1.5` e abstém nativamente em `0x00` quando o suporte máximo de mundo/bus cai abaixo de `vacuum_kappa`.
   - `VirtualGhostJumpDelta` realiza sondagem especulativa multi-ramo com penalidade repulsiva de ciclo sem clonar nem mutar `ScarBusStateO1`.
5. **Síntese Geométrica Opcional `PointScarFlow 3D`:**
   - Quando `enable_point_3d != 0`, transporta deterministicamente pontos da esfera de Fibonacci $S^2$ condicionados por `z_world` via `POINT3D_POLES` + `POINT3D_VEL_E8` em $\le 4\text{ MiB}$ de workspace (com scratch `Tsallis-1.5` disjunto em `__global__` `d_flow3d_ws`, imune ao truncamento genérico SMEM de `ptxas` em `sm_120`).
6. **Plasticidade Elástica `UVV(8,16) <-> UVV(4,0) <-> L8`, Promoção Isométrica 7-Eixos & Cura `ATLS`:**
   - O substrato canônico `Gosset E8` (`scar_build_canonical_e8_lut256`) opera sobre a casca $\|u\|_2^2 = 8.0$ (**`RMS = 1.000`** por coordenada; casca externa $H_8$ com $\|u\|_2^2 = 18.0$, `RMS = 1.500`) somada a Vernier sub-Voronoi `4-bit` (`1/16`) ou `8-bit` (`1/256`) em `[-0.50, +0.50)` e cicatriz rápida `bp_f16 @ ap_f16`.
   - Transições de Voronoi avaliam o alvo não-clampado antes de recentrar o Vernier (eliminando aprisionamento em `0x00` ou $D_8$); linhas promovidas `0x00` despertam suavemente na bola $B^D$ (`allow_subunit = 1`) sem choque de normalização; ciclos promovidos `m >= M0` usam semente `tb_bot = -tb_top` com `gamma_scar = 0.0f` (`handoff_logit_cos == 1.0000000` no Dia 0 e acoplamento construtivo no treino/exportação); e o annealing cristalino `ATLS` refina `(A_tern, B_tern, gamma_scar)` e `E8` em 2 passes sobre o `W_tot` verdadeiro antes de zerar `Vernier` e `bp_f16`.

---

## 3. Catálogo Canônico dos 14 Componentes em `native/` (Checklist Passo 0)

| # | Componente Proprietário | Implementação Nativa Canônica (`native/`) |
| :-: | :--- | :--- |
| **1** | Cristal `Gosset E8` (`1.000 bpw` + `0x00` + `H_8`), `D4 VQ4`, `GF(8)` Kerdock & `FWHT-64` | `include/scar_math_2e.h`, `src/c99/scar_codec_simd.c`, `src/cuda/e8_substrate.cu` |
| **2** | Cicatrizes Ternárias $C^1$ `2-bit` sem `STE`, `UVV(8,16)` Vernier & `Riemannian Muon` | `include/scar_math_2e.h`, `src/cuda/e8_substrate.cu`, `src/cuda/uvv_titan_engine.cu` |
| **3** | Splitting Sterbenz–Dekker ($2^E$), Máscaras `uint64` & Containers `mmap` + `CRC32` | `include/scar_containers.h`, `src/c99/scar_container.c`, `src/c99/scar_zarr3_codec.c` |
| **4** | Fluxo Simplético Reversível `Cayley–Woodbury` (`Schur+Strang`) & Promoção 7-Eixos | `src/cuda/cayley_mos_grouped.cu`, `src/c99/scar_container.c`, `tools/scar_expand_isometric.c` |
| **5** | Tempo Próprio `SO(2)` (opcional), Sensor Reflexo & Despacho Indireto `G0 / S1 / S2` | `src/cuda/frontend_f2_scouts.cu`, `src/cuda/uvv_titan_engine.cu`, `src/metal/scar_metal_infer.mm` |
| **6** | `ByteShockFrontEnd` UTF-8 & Compactação Física `CSR` (`F2` `T -> T_pulsos`) | `src/cuda/frontend_f2_scouts.cu`, `src/metal/scar_infer_shaders.metal`, `src/c99/scar_engine_cpu.c` |
| **7** | `Tsallis-1.5`, Temperatura Adaptativa `cap_gain` (`m_8`), Vácuo `0x00` & `Pull-Push P1` | `include/scar_math_2e.h`, `src/cuda/uvv_titan_engine.cu`, `src/metal/scar_infer_shaders.metal` |
| **8** | `SCache` $\mathcal{O}(1)$ (`delta_bytes == 0`), `SlidingRing` & `Chunkwise WY` (Fwd + Rev) | `include/scar_api.h`, `src/cuda/scache_uscar_rrr.cu`, `src/metal/scar_infer_shaders.metal` |
| **9** | `BiorthogonalDualWheel`, Projetor Oblíquo `Behrens–Scharf` & Subespaço Nulo `Block-64 V1` | `src/c99/scar_codec_simd.c`, `src/cuda/scache_uscar_rrr.cu`, `src/cuda/e8_substrate.cu` |
| **10** | `Tri-Compass` (`Delta-Origin`) & `GoldenSlice` Obrigatório (`P_perp_lang`) | `src/cuda/uvv_titan_engine.cu`, `src/metal/scar_infer_shaders.metal`, `src/c99/scar_engine_cpu.c` |
| **11** | `S1 Frontier Scouts`, `VirtualGhostJumpDelta` Lookahead & Anti-Loop Repulsivo | `src/cuda/frontend_f2_scouts.cu`, `src/cuda/uvv_titan_engine.cu`, `src/metal/scar_metal_infer.mm` |
| **12** | Semente `PPMI-1.5` (`Jacobi-SVD`), Autômato de Sufixos $\mathcal{O}(N)$ & Auto-Grow `ATLS` | `src/corpus/scar_corpus_ppmi.c`, `src/cuda/uvv_titan_engine.cu`, `src/cuda/scar_train_main.cu` |
| **13** | `MoS` Agrupado `2-bit` & Cartuchos `.uscar v2` (`RRR` Online + Wipe GDPR `0x00` `< 1 ms`) | `src/cuda/cayley_mos_grouped.cu`, `src/cuda/scache_uscar_rrr.cu`, `src/c99/scar_uscar_v2.c` |
| **14** | `PointScarFlow 3D` Opcional (`S^2` Fibonacci + `Gosset E8` + `Tsallis-1.5`) | `src/cuda/uvv_titan_engine.cu`, `src/metal/scar_infer_shaders.metal`, `src/c99/scar_engine_cpu.c` |
