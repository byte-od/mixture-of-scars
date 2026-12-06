# Roadmap Soberano `native/` (`MoS` + `SCache` $\mathcal{O}(1)$)

> **Diretriz Inviolável ([AGENTS.md](../AGENTS.md)):**
> Toda evolução ocorre 100% em `native/` (`C99/C11 SIMD`, `Apple Metal/MSL Zero-Copy`, `NVIDIA CUDA 80GB C++20/PTX/WMMA`), com zero Python/PyTorch/NumPy/autograd, zero Gaussianas desde $T = 0$, zero-sync nos hot paths GPU e `SCache` estritamente $\mathcal{O}(1)$ em memória ($\Delta\text{bytes} = 0$).

---

## 1. Status Concluído
- **Estabilização & Revisão Adversarial em Pares (`CLEAN_ZERO_BUGS`):** correções de `§3.1/#6` (`r_s % 4 != 0`), `Flaws A–H`, `GPU-1..GPU-6`, `V4-01..V4-08`, blindagem Lei 1 de containers `mmap` + `scar_spans64_verify_disjoint` + `CRC32`, *tombstones* GDPR multi-espelho em `.uscar v2` e higiene `SCAR_TEST_TMPDIR`.
- **Validação `100%` em `NVIDIA RTX PRO 6000 Blackwell` (`sm_120`, `96 GiB VRAM`):** `test_c99_phase0` (`8/8`), `test_scar_lean_native` (`5/5`) e `test_titan_cuda` (**`90/90` checks aprovados**, `0` warnings, `0` crashes CUDA, `Gate 7.3` `logit_cos = 0.999861` com envelope homotético `16:1`).
- **Cristal `Scar Lean D=512` em `TinyStories` + Paridade Cross-Hardware (`Blackwell CUDA` $\to$ `Apple Metal M2 Zero-Copy`):** treino soberano `@no_grad` (`450` passos em `.scarshard` `128 MiB`, `loss 3.7639 -> 0.6019`, `SCache_dB == 0`, `VRAM = 61.21 MiB`), exportado em [artifacts/scar_lean_colab/](../artifacts/scar_lean_colab/) (`.sfield.scar v9` `7.6 MiB`, `.uscar v2` `9.5 MiB`, `.stel v1` `32 KiB`, `CRC32 = OK`) com geração UTF-8 byte a byte `160/160` idêntica entre `CUDA sm_120` e `Apple Metal M2 Zero-Copy`.
- **Notebook & Runbook Colab 80GB (`Scar Lean L1..L8`):** [Scar_Lean_Train_Colab_80GB.ipynb](./colab/Scar_Lean_Train_Colab_80GB.ipynb) e [colab_cuda_80gb_runbook.md](../.agents/skills/scar-native-engineering/references/colab_cuda_80gb_runbook.md) com presets calibrados, runner assíncrono e protocolo de desligamento imediato (`0.00/hr`).

---

## 2. Marcos Pendentes (`M1–M7` em `native/`)

| Marco | Escopo Principal |
| :--- | :--- |
| **M1** | Núcleo C11/SIMD unificado (`scar_parallel_chunks`, `scar_arena_t`, `VQ4`, `E8` decode/gather vetorizados NEON/AVX2, `< 0.5 µs`/bloco). |
| **M2** | Encoders 2D nativos (`VQ4`/`E8`, `ASVD INT4` via `scar_jacobi_svd_tall_f64`, infill em `double`, preservação bitwise `-0.0f`) e `SCache` físico unbounded. |
| **M3** | Blindagem numérica `SCache` físico ($2^E$ incondicional + EWMA bidirecional) e `P_biorth` / `OSP` robusto bifurcado. |
| **M4** | `ScarCodecND` + `SCARNDv1` `mmap` & extensão `SZR6` Zarr v3 N-D (`1..32`, 14 dtypes, `ScarStrideView` in-place, zero `malloc`). |
| **M5** | Paridade & aceleração GPU nativa (`Metal` + `CUDA`) compartilhando contratos C11 (`D4 VQ4`, `ScarCodecE8`, `ScarCodecND`, `SCache` físico, `P_biorth`/`OSP`, `SZR6` 14 dtypes) + **Pesquisa $\mathcal{O}(1)$ estilo `SCache` para `Chunkwise WY`** *(Seção 3)* + **Transições de Marcha e Cristalização Exatamente Isométricas (`cos == 1.0000000`)** *(Seção 4)*. |
| **M6** | Laboratório de física 100% nativo (`libscar_physics_io`, parsers FITS/NetCDF3/EDF/WFDB212/GeoCSV + `PhysicalScarLab`) e sinergia `Gate G0` / Cayley pré-`E8`. |
| **M7** | Auditoria final de pureza (`otool -L` / `ldd` sem libs externas, varredura estática `AGENTS.md`, `SCache delta_bytes == 0` em $T = 50.000$ e $200.000$) e arquivamento definitivo de código legado fora de `native/`. |

---

## 3. Frente Dedicada (Marco M5): Soluções $\mathcal{O}(1)$ estilo `SCache` para o `Chunkwise WY`

- **Gargalo identificado:** `cuda_wy_fwd_scan` e `cuda_wy_bwd_scan` ([scache_uscar_rrr.cu](./src/cuda/scache_uscar_rrr.cu)) já mantêm o estado persistente `ScarBusStateO1` estritamente $\mathcal{O}(1)$ em memória ($\Delta\text{bytes} = 0$ em $T$), porém executam $T / C$ recorrências sequenciais de chunks por passo (`wy_chunk_size = 16` → `128` passos sequenciais em `T = 2048`), tornando a profundidade temporal proporcional a $T$ em horizontes longos (`T >= 2048`).
- **Direções de pesquisa/engenharia soberana a explorar** *(100% Pós-Backprop `@no_grad`, 100% Zero-Sync, Zero-Gaussiana, `SCache delta_bytes == 0`)*:
  1. **Prefix-Scan Paralelo Associativo ($\mathcal{O}(\log(T/C))$):** compor operadores afins/ortogonais de transição entre chunks `WY` $(A_c, B_c)$ diretamente na GPU por árvore binária paralela sem aumentar o footprint persistente nem alocar fita $\mathcal{O}(T)$.
  2. **Agregação de Profundidade Constante estilo `SCache` guiada por surpresa:** saltar chunks de baixa surpresa (`beta -> 0`) via `Gate G0` / compactação `F2` e substituir varreduras sequenciais longas por `WY` local em janela fixa acoplada a consultas $\mathcal{O}(1)$ no `BiorthogonalDualWheel` e cartuchos `.uscar v2`, desacoplando o tempo de parede por passo de $T$.
  3. **Preservação Exata do Adjunto Analítico Reversível $\mathcal{O}(1)$:** assegurar derivadas analíticas exatas (validadas por diferenças finitas centrais em [test_titan_cuda.cu](./tests/test_titan_cuda.cu)) em ambas as variantes, sem reintroduzir autograd ou fita de ativações $\mathcal{O}(L \cdot T)$.
- **Critérios objetivos de aceitação:**
  - `SCache delta_bytes == 0` invariante para $T \to \infty$ (sem teto artificial de `34.8 KB`).
  - Erro relativo por diferenças finitas centrais `rel_l2 < 2e-3` no pullback de `SCache` (`Gate 3` de `test_titan_cuda`).
  - Zero sincronismos bloqueantes host-device nos hot paths ativos e ganho mensurável de `ms/step` em `T = 2048..16384` em `NVIDIA CUDA 80GB`.

---

## 4. Frente Dedicada (Marco M5): Matemática Exatamente Isométrica (`logit_cos == 1.0000000`) em 100% das Transições de Marcha `UVV <-> L8`

- **Estado atual:**
  - Os upshifts (`L8(0,0) -> UVV(4,0) -> UVV(8,16)`), a promoção geodésica isométrica 7-eixos (`Phase 1 Lean -> Phase 2 Titan`, `Gate 9`) e a exportação cristalina `Scar Lean L8 -> .sfield.scar v9` (`Gate 8.4`) já operam com **`logit_cos == 1.0000000` (`0.0-ULP` de deriva)**.
  - Nos downshifts diretos pós-treino (`UVV(8, r_fast) -> UVV(4, 0)` e `UVV(4, 0) -> L8(0, 0)` sem resfriamento prévio em `L8`), o envelope diádico homotético `16 * [-8, +7] = [-128, +112]` (`[-0.5000, +0.4375]`) + consolidação contínua de `d_bp_f16` elimina o corte de borda e mantém `logit_cos > 0.9998`, porém ainda resta o arredondamento escalar residual $\Delta_4 / 2 = 2^{-5}$ (em `8 -> 4`) ou $\Delta_{\text{Voronoi}}$ (em `4 -> 0`) quando a marcha é trocada instantaneamente com Vernier ativo no `forward`.
- **Objetivo matemático soberano:** tornar **toda** transição de marcha e cristalização (`UVV(8, r_fast) <-> UVV(4, 0) <-> L8(0, 0)` e `anneal_and_export_v9`) **identicamente isométrica (`pre/post logit_cos == 1.0000000`, `max_abs_diff == 0.0f`)**, com zero pesos sombra `FP32` e zero autograd:
  1. **Operador `Forward` Estritamente Aninhado no Reticulado-Alvo + Velocidade Sub-Voronoi `Zero-Shadow`:** generalizar o princípio `L8` ([e8_substrate.cu](./src/cuda/e8_substrate.cu)) para todas as marchas `UVV`, avaliando o `forward` exatamente sobre o reticulado cristalizável alvo enquanto `Vernier` / `d_mom_q` (`Block-64 INT8/INT4`) e `bp_f16 @ ap_f16` atuam como acumuladores simpléticos de fase/velocidade com realimentação exata de salto de Voronoi ($\Delta W_{\text{forward}} \equiv 0$ no instante do *downshift*).
  2. **Homotopia Simplética de Drenagem Exata ($\lambda: 1 \to 0$):** quando `bp_f16` ou `Vernier` fino participarem diretamente do `forward` durante janelas de alta plasticidade, drenar $\lambda \cdot (\text{vor}_{\text{fine}} + \sqrt{I}\, bp @ ap) \to 0$ com transferência exata para saltos discretos `Gosset E8` + cicatriz ternária `2-bit` rank-deflacionada (`Gram-Schmidt ATLS`) antes da troca de marcha, garantindo resíduo identicamente nulo na fronteira de comutação.
  3. **Fatoração `ATLS` Ortogonalizada por Posto (Deflação `Rank-by-Rank` Consciente de `Vernier`):** substituir a projeção paralela `B^T R` por deflação sequencial exata sobre os postos $r = 0 \dots r_s - 1$ no complemento de `E8 + Vernier`, impedindo colapso de posto e garantindo monotonicidade estrita $\|W_{\text{tot}} - \widehat{W}\|_F$.
- **Critérios objetivos de aceitação:**
  - `pre/post logit_cos == 1.0000000` (`1.0 - cos < 1e-7`, `0.0-ULP` na fronteira de comutação) em **todos** os sentidos `UVV(8,16) <-> UVV(4,0) <-> L8(0,0)` e na exportação `.sfield.scar v9` (`Gate 6`, `Gate 7.3`, `Gate 8.4` e `Gate 9` de `test_titan_cuda`).
  - Zero pesos sombra `FP32` `[O, I]`, `SCache delta_bytes == 0`, 100% Zero-Sync e 100% Pós-Backprop.
