# Roadmap Canônico de Publicações — Ecossistema Nativo MoS + SCache + ScarCodec (`paper_latex/`)

> **Princípio Editorial Soberano:** Cada paper desta série possui **contribuição científica independente**, **escopo estritamente delimitado** (zero autoplágio ou duplicação de reivindicações), **reprodutibilidade em execução única** a partir de `native/` (zero Python/PyTorch/NumPy dentro do código produtivo) e aprovação obrigatória no **Gate de 3 Pareceristas Independentes (`3/3 VERDICT: CLEAN_ZERO_BUGS`)** definido em [scientific_publishing_gate.md](../.agents/skills/scar-native-engineering/references/scientific_publishing_gate.md).

---

## 1. Visão Geral da Série (9 Trilhas Independentes — 3 Publicadas + 6 em Evolução)

> **Atualização Pós-Exploração Matemática (13 Especialistas, `25/25` Micro-Experimentos C11):** A série foi amadurecida de 5 para **9 trilhas editoriais sem sobreposição**, separando rigorosamente **Paper 2a** (IA soberana pós-backprop do zero) de **Paper 2b** (estudo de operadores sobre checkpoint externo `Qwen3-32B`), registrando a extensão científica **Paper 1b** e inaugurando **3 novas fronteiras independentes** (**Papers 4, 5 e 6**).

| ID | Diretório Alvo | Título / Escopo Central | Alvos (Venues / arXiv) | Status Atual |
| :--- | :--- | :--- | :--- | :--- |
| **Paper 0** (+ `v2`) | [`paper0_unified_mathematics/`](paper0_unified_mathematics/) | **Fundamentos Matemáticos & Operadores Unificados** (`2^E` Sterbenz–Dekker + CLZ DAZ-imune, `Gosset E8` $\mathbb{Z}_2$ $\mathcal{H}_8^*$ / `E8-MultiShell` com gate de curtose, Surrogate Ternário $C^5\setminus C^6$ & $\psi^{\mathrm{hard}}$, `Cayley–Woodbury` Strang/bypass $2r$, `Behrens–Scharf` igualdade espectral exata, `Tsallis-1.5` Newton ativo + dualidade Bregman–Helmholtz, $\mathbb{F}_2$ CRC32 4 KiB, `Noble-8` 128-bit Split-Modular & $\mathbb{Z}_4$-Kerdock MUBs) | `math.NA` / `cs.IT` / `SIAM J. Sci. Comput.` / `IEEE TIT` | **PUBLICADO NO ZENODO (`10.5281/zenodo.25334547`, `3/3 CLEAN_ZERO_BUGS`, commit `9c35b04`); Addendum `v2` mapeado** |
| **Paper 0.1** (+ `v2`) | [`paper0_1_o1_streaming_engine/`](paper0_1_o1_streaming_engine/) | **Motor Nativo de Dados Contínuos/Massivos Ultra Leve com RAM Constante ($\mathcal{O}(1)$)** (`ScarPhysicalSCacheO1` $\Delta\text{bytes}=0$, `Thm P0.1-1..3`: retenção Grassmanniana, híbrido `FD+SCache` com promoção coerente `B_cand`, Tikhonov por slot $\lambda_i^*$, downdate Schur $\mathcal{O}(M^2)$, árvore $\sqrt{B}$ $E_8$ em `.uscar v2`, fix Metal `Dw > 4096`, `NAB`/`SMD`/`MIT-BIH` $10^7\text{--}10^8$) | `cs.DB` / `cs.OS` / `VLDB` / `SIGMOD` / `SOSP` / `USENIX ATC` | **PUBLICADO NO ZENODO (`10.5281/zenodo.25308166`, `3/3 CLEAN_ZERO_BUGS`, commit `0a12018`); Extensão Journal `v2` mapeada** |
| **Paper 1** / **1b** | [`paper1_scientific_scarcodec/`](paper1_scientific_scarcodec/) | **Codec Científico / Física (`ScarCodec`)** (`SC2DSCAR v2/v3`, `SCARNDv1`, `SZR6 v2`, `ScarBlockViewV6` $\mathcal{O}(1)$, `ZERO_MASK`/`POPCNT_NANMASK`, `Behrens–Scharf` LIGO, 25 arquivos públicos 1992–2026) · **Extensão 1b:** `Branch C` 2-estágios (Spatial-Sign + MP $q_{25}$ + TW), `SCARNDv1` SVD Multi-Probe `FWHT` coprimo + `POPCNT_NANMASK` 3D + `W-SVD`, `Masked Block-8 LDLQ + E8-MS` (`+3.71 dB` em FOV 50%) e `D4 VQ4` simétrico | `cs.DC` / `astro-ph.IM` / `ACM TOMS` / `SC` / `IEEE TPDS` | **PUBLICADO NO ZENODO (`10.5281/zenodo.25297999`, `3/3 CLEAN_ZERO_BUGS`, commit `eb455b7`); Paper 1b planejado** |
| **Paper 2a** | `paper2a_sovereign_ai_mos/` *(planejado)* | **Arquitetura de IA Soberana Pós-Backprop (`MoS` + `SCache O(1)`)** (UTF-8 `ByteShock` + `F2 CSR`, `UVV(8,16)`, `Riemannian Muon`, `Chunkwise WY` gauge contrativo + replay, `MoS` Dual-Cone `FWHT` + `Sinkhorn-Perm`, adjunto Clarke `m_8`, ponte `L_FY -> bpb_eps` sem Softmax, `V1` escala-invariante, `PPMI-1.5` alternado, `PointScarFlow 3D` Polar $\mathbb{R}_+\times S^2$, `ATLS` `Lean -> Titan`) | `cs.LG` / `cs.AI` / `ICML` / `NeurIPS` / `ICLR` | **Waves 1–4 validadas em L4/T4/Metal; Wave 5 ("Mapa de Ouro Titan") em andamento + campanha longa G4 96 GiB** |
| **Paper 2b** | `paper2b_qwen3_e8_operators/` *(planejado)* | **Estudo Extremo de Operadores em Checkpoint Externo (`Qwen3-32B`)** (`Cauchy–Schwarz 2^E`, `FWHT-1024`, `Block-8` $8\times 8$ $\mathbf{L}\mathbf{D}\mathbf{L}^\top$, `E8-MultiShell`, `INT4-B64 + COL_SPIKE_FP16` cortando vazamento `34.4% -> 1.8%`, Zero-STE Pass 2, `P_⊥CJK` e inferência Zero-Copy no Mac M2 Pro 16 GB vs `llama.cpp`) | `cs.LG` / `cs.AR` / `MLSys` / `ICLR` | **Plano técnico v3 auditado (`3/3 CLEAN_ZERO_BUGS`); estritamente separado do Paper 2a** |
| **Paper 3** | `paper3_native_cybersecurity/` *(planejado)* | **Cibersegurança Nativa Fail-Closed, Unlearning Exato & Defesa em Streaming $\mathcal{O}(1)$** (`W_fast` de Precisão Woodbury comutativa `0.00%` dano colateral + isolamento por sujeito, envelope `CRC32` + ChaCha20-Poly1305 AEAD + KEK off-FTL ratcheted + `F_FULLFSYNC`, guarda anti-Boiling-Frog `DualPH` `0.0%` FP, `Branch C` em IDS `UNSW-NB15`/`CIC-IDS2017` + `libFuzzer` `100M+`) | `cs.CR` / `IEEE S&P` / `USENIX Security` / `CCS` / `NDSS` | **Ataques e defesas provados em micro-experimentos C11; pronto para implementação local e benchmarks IDS/fuzzing** |
| **Paper 4** *(novo)* | `paper4_symplectic_crystal_integrators/` *(novo)* | **Integradores Simpléticos e Cristalográficos em Precisão Finita** (`Cayley–Woodbury` Strang adaptativo + bypass $2r$ + `2-Slice FP16 Dekker` preservando $\widehat{\Omega}^\top=-\widehat{\Omega}$ exata + `E8 ⊕ E8` / `BW16` + `Noble-8` 128-bit em N-corpos, órbitas e PDEs; erro `2.378e-6` vs `22.98%` do RK4 em 10k passos — **`96.600×` melhor**) | `math.NA` / `SIAM J. Sci. Comput.` / `J. Comput. Phys.` / `ACM TOMS` | **Fronteira A aberta e validada em C11 (`vis_calc Exp 3`)** |
| **Paper 5** *(novo)* | `paper5_federated_scache_unlearning/` *(novo)* | **`SCache` Federado Zero-Copy & Unlearning Multi-Tenant Verificável** (Fusão federada comutativa exata $A_{\mathrm{global}}^{-1}=(\lambda I+\sum_k B_k)^{-1}$ sem troca de dados crus ou gradientes + subtração distribuída de Woodbury + árvore de chaves ponturáveis GGM + AEAD `.uscar v2` + `DualPH` distribuído) | `cs.CR` / `cs.DC` / `ACM CCS` / `PODC` / `NSDI` / `EuroSys` | **Fronteira C aberta sobre a comutatividade exata de `Paper 0.1 + Paper 3`** |
| **Paper 6** *(novo)* | `paper6_unified_memory_codesign/` *(novo)* | **Co-Design Hardware-Nativo em Memória Unificada & `SZR6 v3` 4D** (Apple Silicon `MTLBuffer bytesNoCopy` multi-janela $\le 4$ + `MTLIndirectCommandBuffer` para `F2 CSR`/`G0/S1/S2` + streaming SRAM por SIMD-group de `.uscar v2` para `Dw > 4096` + CUDA `Dekker-WMMA` Zero-Sync + extensões `SZR6 v3` para cubos 4D de PDEs + leis de Joule/token e banda) | `cs.AR` / `ISCA` / `ASPLOS` / `MICRO` / `MLSys` | **Fronteira B aberta sobre `Paper 2a/2b` e `native/src/{metal,cuda}`** |

---

## 2. Grafo de Dependências, Citações Cruzadas e Ordem Recomendada de Publicação

```mermaid
flowchart TD
    P0["Paper 0 (+v2): Matemática Unificada\n(PUBLICADO — 10.5281/zenodo.25334547)"]
    P01["Paper 0.1 (+v2): Motor Streaming RAM O(1)\n(PUBLICADO — 10.5281/zenodo.25308166)"]
    P1["Paper 1 / 1b: Codec Científico / Física\n(PUBLICADO — 10.5281/zenodo.25297999)"]
    P2a["Paper 2a: IA Soberana Pós-Backprop\n(EM CURSO — MoS + Titan Wave 5 / G4)"]
    P2b["Paper 2b: Operadores em Qwen3-32B\n(PLANEJADO — E8-MS + INT4-B64 Metal)"]
    P3["Paper 3: Cibersegurança Fail-Closed\n(PRÓXIMO — Woodbury + AEAD + DualPH)"]
    P4["Paper 4: Integradores Simpléticos\n(NOVA FRONTEIRA A — Cayley + Dekker)"]
    P5["Paper 5: SCache Federado & Unlearning\n(NOVA FRONTEIRA C — Comutativo)"]
    P6["Paper 6: Hardware Unified-Memory & 4D\n(NOVA FRONTEIRA B — Metal/CUDA/SZR6 v3)"]

    P0 -->|"provas e operadores"| P01
    P0 -->|"v2 e Branch C / E8-MS"| P1
    P0 -->|"geometria, WY e adjunto"| P2a
    P0 -->|"Cauchy-Schwarz 2^E e Block-8"| P2b
    P0 -->|"Branch C, 0x00 e CRC32"| P3
    P0 -->|"Cayley + Dekker + Noble-8"| P4
    P01 -->|"engine SCache O(1)"| P2a
    P01 -->|"engine .uscar v2"| P3
    P01 -->|"memória O(1) distribuída"| P5
    P3 -->|"Woodbury + AEAD + DualPH"| P5
    P2a -->|"despacho indireto e WMMA"| P6
    P2b -->|"multi-janela bytesNoCopy"| P6
    P1 -->|"SZR6 v2 -> v3 4D"| P6
```

### Status Atual & Ordem Estratégica dos Próximos Passos
1. **[CONCLUÍDO — PUBLICADO] Paper 1 (`Codec Física`):** `DOI 10.5281/zenodo.25297999` (commit `eb455b7`, `3/3 CLEAN_ZERO_BUGS`, 25 arquivos públicos 1992–2026).
2. **[CONCLUÍDO — PUBLICADO] Paper 0.1 (`Motor Streaming O(1)`):** `DOI 10.5281/zenodo.25308166` (commit `0a12018`, `3/3 CLEAN_ZERO_BUGS`, 14 streams / 22 arquivos SHA-256, $T = 10^7$ frames com $\Delta\text{RSS} = 0$).
3. **[CONCLUÍDO — PUBLICADO] Paper 0 (`Matemática Unificada`):** `DOI 10.5281/zenodo.25334547` (`3/3 CLEAN_ZERO_BUGS`, commit `9c35b04`, Teoremas 1–8 confirmados inclusive `Thm 3` $C^5\setminus C^6$; Addendum `v2` planejado com DAZ-CLZ, `Noble-8` 128-bit, $\psi^{\mathrm{hard}}$, `Behrens–Scharf` exato `25.657441`, `Tsallis-1.5` ativo e dualidade Bregman–Helmholtz).
4. **[CONCLUÍDA — Wave 5 ("Mapa de Ouro Titan")] + Campanha Longa G4 96 GiB (`Paper 2a`):**
   - Aplicadas e certificadas em `native/` (`sm_80`/`sm_89`/`sm_120` + Apple Metal + C99) as correções matemáticas de alto impacto do Titan (`DAZ-CLZ`, `Noble-8` 128-bit, `Chunkwise WY` gauge contrativo + replay `WyBwdMode == 1`, adjunto `m_8` de Clarke + Euler, bypass `Cayley` `S_t > 10^4`/`10^2`, `Sinkhorn-Perm` `0.0-ULP` bijetivo, `psi_prime` endurecido no caminho discreto 2-bit, `V1` puramente escala-invariante, `PPMI-1.5` alternado 16-iter, unificação `0x00` e fix Metal `Dw > 4096` + `Dw % 64`).
5. **[PRÓXIMAS TRILHAS PARALELAS] Paper 3 (`Cibersegurança` 100% local), Paper 2b (`Qwen3-32B` Mac M2 Pro) e Novas Fronteiras `Papers 4, 5, 6`:**
   - **Paper 3:** implementar `W_fast` Woodbury (`0.00%` colateral), ChaCha20-Poly1305 AEAD + KEK off-FTL + `F_FULLFSYNC` e guarda `DualPH`, rodando `UNSW-NB15`/`CIC-IDS2017` e `libFuzzer` `100M+`.
   - **Paper 2b:** executar PoC `Qwen3-32B` (`E8-MultiShell` + `INT4-B64` + `COL_SPIKE_FP16`) no Mac M2 Pro 16 GB pareado contra `llama.cpp`.
   - **Papers 4, 5 e 6:** executar benchmarks dedicados de integração simplética (`N`-corpos/orbital/PDE), agregação federada comutativa e co-design hardware Apple Silicon/CUDA + `SZR6 v3` 4D.

---

## 3. Detalhamento Técnico, Provas Já Existentes vs. Gaps por Paper

### Paper 0 — Fundamentos Matemáticos & Operadores Unificados
- **Tese central:** Um conjunto mínimo de operadores numéricos exatos em ponto flutuante ($2^E$ Sterbenz–Dekker, reticulados ótimos $E_8$/$D_4$, cicatrizes ternárias $C^1$ racionais, fluxo simplético reversível de Cayley–Woodbury, projeção oblíqua de Behrens–Scharf, geometria `Tsallis-1.5` Fenchel–Young e quadros harmônicos Zero-Gaussianos) unifica compressão científica, memória de fluxo $\mathcal{O}(1)$ e aprendizado sem autograd.
- **Já implementado e validado em `native/`:**
  - Splitting exato $2^E$ + emulação `uint64` `0-ULP` (imune a FTZ em GPU FP32) e `Dekker` double-single (`scar_math_2e_core.inc`, `scar_math_2e.h`, `scar_operator_core.c`).
  - `Gosset E8` Conway–Sloane $\mathcal{O}(8)$ + `D4/F4` 249-codeword + `FWHT-64` Rademacher.
  - Teorema da Zona Morta de $H_8$ (`93,75%` dos cones fora de $H_8$) e solução diádica 0-ULP `E8-MultiShell` `{0.50, 0.8125, 1.125, 1.625}` (`> 0.994` eficiência radial, `5.09 -> 5.75 dB` SQNR; especificado em [POC_QWEN3_32B_GOSSET_E8_PLAN.md](../docs/POC_QWEN3_32B_GOSSET_E8_PLAN.md)).
  - Fluxo simplético reversível `Cayley–Woodbury` (`Schur 2×2` + Strang), pullback tangente Riemanniano $\langle \nabla_w, w \rangle = 0$ e `Riemannian Muon`.
  - Projetor oblíquo de `Behrens–Scharf` com cota $\|P_{\mathrm{BS}}\|_2^2 \le 1/\sin^2\theta_{\min}$ e `Branch C` ($U_S^\perp$ + limiar Marchenko–Pastur com $\|P_{\mathrm{Branch\,C}}\|_2 = 1.00$).
  - Subespaço nulo Kalman `Block-64` (`V1`), `GoldenSlice` ($P_{\perp\text{lang}}$), perda Fenchel–Young `Tsallis-1.5` exata ($L_{\text{FY}} \ge 0$) e quadros harmônicos determinísticos Zero-Gaussianos (`GF(8)` MUB, Fresnel + MGS2 QR, `Noble-8 QMC`).
- **Gaps a fechar antes da submissão:**
  1. Redigir demonstrações formais fechadas (Teoremas + Lemas + Apêndice de provas) para: (a) estabilidade `0-ULP` da equilibração bilateral $2^E$ com expoente composto em $[-600, 260]$; (b) Teorema da Zona Morta de $H_8$ e otimalidade de cobertura de `E8-MultiShell`; (c) preservação simplética/ortogonalidade e erro de reversão do passo `Cayley–Woodbury` em `FP32`/`FP16-Dekker`; (d) propriedades de contração/estabilidade do adjunto `Chunkwise WY`; (e) cota exata de amplificação de ruído térmico em `Behrens–Scharf` e `Branch C`.
  2. Montar suíte reprodutível puramente numérica (`paper0_unified_mathematics/reproducibility/`) em C11 verificando numericamente cada cota teórica em `±FLT_MAX`, subnormais `1e-42`, `18` décadas dinâmicas e condições de contorno extremas.
- **Fronteira de escopo:** Sem benchmarks extensos de observatórios (Paper 1), sem sistemas de streaming em produção (Paper 0.1) e sem treino LLM completo (Paper 2).

---

### Paper 0.1 — Motor Nativo de Dados Contínuos/Massivos Ultra Leve com RAM Constante ($\mathcal{O}(1)$)
- **Tese central:** É possível ingerir, indexar, recordar anomalias raras e drenar fluxos contínuos massivos ($T \to \infty$, dezenas de milhões de frames/eventos) com **crescimento estritamente nulo de RAM ($\partial M / \partial T \equiv 0$, $\Delta\text{bytes} = 0$)**, latência determinística sub-microssegundo/microssegundo sem GC/alocação dinâmica, persistência `mmap` zero-copy em cartuchos `.uscar v2` com `CRC32` incremental $\text{GF}(2)$ e apagamento cirúrgico `0x00` em `< 100 µs`.
- **Já implementado e validado em `native/`:**
  - `ScarPhysicalSCacheO1` com fórmula fechada de arena 64B-alinhada $M(C, K)$ e zero `malloc` em `ingest`/`recall` (`scar_scientific_scache_proj.c`).
  - Roda Dupla Biortogonal Cholesky + recuperação esparsa `Tsallis-1.5` (`Entmax-1.5`) + drenagem online `RRR` (Woodbury) para `.uscar v2` (`scar_uscar_v2.c`).
  - Apagamento `0x00` em RAM `mmap` com `CRC32` $\text{GF}(2)$ verificado em mediana `49.0 µs` (IQR `2.0 µs`).
  - Varredura `Chunkwise WY` em SRAM (`scache_uscar_rrr.cu`) + teste de horizonte `50,000` frames (`SCache 4/4` vs. `Ring-512 0/4`) e dados reais (`PhysioNet EEG`, `MIT-BIH 119`, `NASA Shuttle`).
- **Gaps a fechar antes da submissão:**
  1. **Escala massiva real ($T = 10^6$ a $10^8$ eventos):** benchmarks contínuos medindo `RSS` real do SO (`getrusage` / `vmmap` / `/proc/self/status`) provando $\Delta\text{RSS} = 0$ durante horas/milhões de frames, vazão (eventos/s, GB/s), latência p50/p95/p99/p99.9 e pressão de memória sob restrição embarcada (ex.: `< 64 KB` L1/L2 SRAM até `< 16 MB`).
  2. **Corpus público massivo de streaming:** adicionar datasets abertos de séries/telemetria longas além de EEG/ECG/Shuttle (ex.: NAB / Numenta Anomaly Benchmark, SMD Server Machine Dataset, NASA SMAP/MSL, IoT/telemetria industrial ou logs contínuos multi-GB).
  3. **Baselines justos da literatura de streaming/sketching:** Frequent Directions SVD (`FD`), `NN-Proto` / Reservoir Sampling com portão de surpresa, `iForest` / `Half-Space Trees` / `RRCF` (Robust Random Cut Forest), `Count-Min` / `Sketch` e anéis FIFO — sempre reportando **orçamento exato de bytes totais (arena + workspace)**, latência e onde cada rival vence (ex.: `FD` em subespaços estacionários como MIT-BIH).
  4. **Decisão editorial coordenada com o Paper 1:** O Paper 1 já cita `SCache` brevemente como módulo companheiro (§3.4, §5.5); o Paper 0.1 aprofunda a arquitetura completa de sistemas (engine `mmap`, multi-cartucho `.uscar v2`, `Chunkwise WY`, p99 latency, escala $10^7+$ eventos, `d_world > 4096` com projeção harmônica `rm_h1_uscar_dw_guard`).

---

### Paper 1 — Codec Científico / Física (`ScarCodec`)
- **Status:** **CONCLUÍDO E APROVADO (`3/3 VERDICT: CLEAN_ZERO_BUGS`, commit `5b73738`).**
- **Diretório & Pacote:** [`paper1_scientific_scarcodec/`](paper1_scientific_scarcodec/) + suíte [`reproducibility/`](paper1_scientific_scarcodec/reproducibility/) + 4 figuras vetoriais integradas + 4 figuras suplementares em [`figures_all25_standalone/`](paper1_scientific_scarcodec/figures_all25_standalone/).
- **Próximo passo imediato:** Revisão visual final do PDF compilado no Overleaf, `git push` e submissão ao arXiv (`cs.DC` / `astro-ph.IM`) e/ou venue alvo (`ACM TOMS` / `SC` / `IEEE TPDS`).
- **Backlog para eventual Paper 1b / Extensão de Journal:**
  - `POPCNT_NANMASK` nativo 3D em `SCARNDv1` (eliminando necessidade de máscara FOV externa em JWST MRS 3D).
  - SVD randomizado/blocado em `SCARNDv1` para superar o gargalo $\mathcal{O}(D_0^3)$ (`0.89 MB/s` em `D0=544`).
  - Execução e `compute-sanitizer` (`memcheck` + `racecheck`) nos kernels CUDA de encode 2D/3D em hardware real.
  - Codificador de entropia leve opcional (sem terceiros) para regimes $0$-ULP e strict-$L_\infty$.

---

### Paper 2 — Arquitetura de IA Soberana Pós-Backprop (`MoS` + `SCache O(1)`)
- **Tese central:** Uma arquitetura de modelagem de sequências e geração 100% pós-backprop (zero autograd, zero tape $\mathcal{O}(L\cdot T)$, zero KV-Cache linear, zero BPE/Softmax, zero inicialização Gaussiana) capaz de treinar em `CUDA 80GB` (`UVV(8,16)` + `Cayley–Woodbury` reverso + `Reverse Chunkwise WY` + `Riemannian Muon` + `ATLS`), crescer isometricamente (`Lean -> Titan`, `logit_cos = 1.0`), rodar inferência zero-copy em Apple Metal e operar em streaming contínuo $\mathcal{O}(1)$ com abstenção epistêmica `0x00` e especulação `VirtualGhostJumpDelta` auditada por Autômato de Sufixos $\mathcal{O}(N)$.
- **Já implementado e validado em `native/`:**
  - Todos os 14 componentes canônicos (`AGENTS.md §4.2`), kernels `2-Slice FP16 Dekker-WMMA`, `Zero-Sync` 100%, avaliação canônica `Tsallis-1.5` Fenchel–Young, paridade `CUDA <-> Metal Zero-Copy` (`160/160` byte-exact), expansão isométrica 7-eixos (`scar_expand_isometric`), `SCache_dB == 0` até `T = 200,000` e convergência inicial em `TinyStories` (`D=512`, `val_cap_loss 2.925 -> 0.0739`).
- **Gaps obrigatórios antes da submissão (rigor top-venue):**
  1. **Campanhas longas de treino em A100/H100 80GB:** convergência completa `Scar Lean -> Titan` e do modelo grande (`171 MiB` / `D=1024..1536`) em corpus público padrão de linguagem em bytes (ex.: `enwik8`/`enwik9`, `FineWeb-Edu`, `PG-19` para contexto longo, além de `TinyStories`), reportando curvas completas de `Tsallis-1.5` Fenchel–Young e métrica comparável em bits-per-byte (`bpb`) para comparação justa com baselines.
  2. **Baselines abertos sob mesmo orçamento de FLOPs/tokens:** Transformer moderno (Llama-style + FlashAttention), SSM linear (`Mamba-2`), `RWKV-6/7` e `xLSTM` — mostrando honestamente onde `MoS + SCache` ganha (memória $\mathcal{O}(1)$ em $T \ge 100\text{k}$, footprint em disco `1.000 bpw`, zero-tape, abstenção `0x00`, unlearning modular `.uscar v2`) e onde Transformers com KV-Cache exato ainda lideram (recall associativo exato de agulha no palheiro em contextos médios).
  3. **Ablação completa dos 14 componentes + `PointScarFlow 3D`:** isolar ganho marginal de `F2 CSR`, `UVV(8,16)`, `V1` Kalman nullspace, `GoldenSlice`, `ATLS`, `Frontier Scouts` e `E8-MultiShell`.
  4. **Sub-trilha prática (Paper 2b ou Seção de Estudo de Caso de Operadores):** PoC `Qwen3-32B` em `Gosset E8-MultiShell` + Cicatriz `INT4 Block-64` no MacBook Pro M2 Pro 16 GB (`6.52–7.40 GB`, `~18–21 tok/s`, pareado contra `llama.cpp` `Q2_K`/`IQ2_XXS`/`Q4_K_M` em WikiText-2 / MMLU / GSM8K / HumanEval — com transparência explícita de que valida os operadores sobre pesos abertos externos, separado do treino soberano do zero).

---

### Paper 3 — Cibersegurança Nativa Fail-Closed, Unlearning Verificável `< 1 ms` & Defesa em Streaming $\mathcal{O}(1)$
- **Tese central:** Propriedades de arquitetura nativa de baixo nível — zero dependências de terceiros, parsers/containers `mmap` verificados contra sobreposição e corrupção (`Lei 1` + `CRC32` + `O_EXCL`), memória episódica modular com apagamento cirúrgico verificável `< 1 ms`, projeção cega `Branch C` contra interferência/envenenamento e abstenção epistêmica `0x00` — formam uma pilha de defesa unificada para sistemas críticos de IA e telemetria.
- **Já implementado e validado em `native/`:**
  - `.uscar v2` `uscar_v2_wipe_gdpr_0x00` em `49.0 µs` (mediana RAM `mmap`) com `CRC32` incremental $\text{GF}(2)$ e verificação exata `0x00_ooc = EXACT`.
  - `Branch C` blind oblique projection com ganho de vazamento $\le 1.0000\times$ e ganho térmico $= 1.00\times$ sob contaminação `100×` (rejeição fail-closed sem explodir variância).
  - `ScarPhysicalSCacheO1` ($\Delta\text{bytes} = 0$, imune a ataques de exaustão de RAM/OOM por janelas infinitas ou *sponge inputs*).
  - Zero dependências compartilhadas de terceiros (`otool -L` / `ldd` `8/8` limpos), `20/20` gates adversariais (`47,214` asserções sob `ASan+UBSan+alignment+-Werror`), parsers fail-closed (FITS 4.0 MEF `MEF-1..16`, `scar_spans64_verify_disjoint`, `O_EXCL` anti-symlink/TOCTOU), em contraste direto com falhas reais de bibliotecas de mercado (ex.: `SPERR 0.8.5` abortando com `SIGABRT` em `NaN`).
- **Gaps obrigatórios antes da submissão:**
  1. **Unlearning verificável end-to-end (GDPR / LGPD) + Mídia Física:** combinar `0x00` wipe em `.uscar v2` com **crypto-shredding AEAD por slot** (para validade real em SSD/NVMe físico, conforme já alertamos honestamente no Paper 1 §5.5!) e avaliar com ataques padrão de *Membership Inference Attack* (MIA) e *Extraction Attack* antes vs. depois do wipe, comparando contra `SISA`, *gradient ascent* e retreinamento completo.
  2. **Benchmarks públicos de Detecção de Intrusão / Anomalias de Rede em RAM $\mathcal{O}(1)$:** avaliar `SCache` + `Branch C` + abstenção `0x00` em datasets padrão de cibersegurança (`UNSW-NB15`, `CIC-IDS2017`/`2018`, `CTU-13` ou `LANL Cyber`) contra `Kitsune` (autoencoder online de rede), `Isolation Forest` streaming e `RRCF`, medindo AUROC/F1, resistência a *adversarial poisoning/evasion* e consumo fixo de RAM sob DDoS/flooding.
  3. **Campanha de Fuzzing Massivo & Segurança de Memória:** executar `libFuzzer` / `AFL++` (`100M+` entradas mutadas por parser/container: `.sfield.scar v9`, `.uscar v2`, `SC2DSCAR v2/v3`, `SCARNDv1`, `SZR6 v2`, FITS MEF, NetCDF-3, DEFLATE) comprovando `0` crashes, `0` leaks, `0` OOB e `0` DoS algorítmico (complexidade garantida sob inputs maliciosos).
  4. **Modelo de ameaças formal (Threat Model):** definir explicitamente o que está dentro e fora do modelo de ameaça (ex.: integridade `CRC32` não-criptográfica vs. extensão HMAC/AEAD para integridade autenticada contra atacante com acesso de escrita ao disco).

---

## 4. Regras de Não-Sobreposição (Anti-Autoplágio) & Gate Obrigatório

1. **Matriz Estrita de Fronteiras Editoriais (9 Trilhas — Zero Autoplágio):** Cada resultado experimental ou teorema principal aparece como contribuição primária em **um único paper**; os demais papers apenas citam o resultado publicado para contexto:

| Contribuição / Teorema / Benchmark Primário | Único Paper Primário | Regra de Citação Cruzada |
| :--- | :--- | :--- |
| $2^E$ + CLZ DAZ, $\mathbb{Z}_2$ $E_8+\mathcal{H}_8^*$ / `E8-MultiShell` curtose-gated, $C^5$ $\psi_\tau$ & $\psi^{\mathrm{hard}}$, `Cayley` Strang/bypass $2r$, `Behrens–Scharf` igualdade exata (`25.657441`), `Tsallis-1.5` Newton ativo + Bregman `0.3905`, $\mathbb{F}_2$ CRC32 4 KiB, `Noble-8` 128-bit & $\mathbb{Z}_4$-Kerdock MUBs | **Paper 0** (+ Addendum `v2`) | Base matemática citada por `0.1, 1b, 2a, 2b, 3, 4, 5, 6` |
| $\Delta\text{bytes}=0$ `ScarPhysicalSCacheO1`, `Thm P0.1-1..3` (retenção Grassmanniana, híbrido `FD+SCache` com promoção coerente `B_cand`, Tikhonov por slot $\lambda_i^*$, Schur $\mathcal{O}(M^2)$, árvore $\sqrt{B}$ $E_8$, fix Metal `Dw > 4096`), `NAB`/`SMD`/`MIT-BIH` $10^7\text{--}10^8$ | **Paper 0.1** (+ Journal `v2`) | Motor de streaming citado por `2a, 3, 5, 6` |
| `SC2DSCAR v2/v3`, `SCARNDv1`, `SZR6 v2`, 25 arquivos públicos (`Paper 1`), + `POPCNT_NANMASK` 3D, `W-SVD` + SVD multi-probe `FWHT` coprimo, `Masked Block-8 LDLQ + E8-MS`, `Branch C` 2-estágios, `D4` unificado (`Paper 1b`) | **Paper 1 / Paper 1b** | Codec científico & alerta FTL `§5.5` citados por `0, 2b, 3, 6` |
| IA 100% Pós-Backprop (`MoS` Dual-Cone `FWHT` + `Sinkhorn-Perm`, `Chunkwise WY` gauge contrativo + replay, `m_8` Clarke adjunto, `PointScarFlow 3D` Polar + 4-passos, `V1` escala-invariante, `PPMI-1.5` alternado, `L_FY -> bpb_eps`), treino `CUDA 80GB` `enwik8`/`FineWeb-Edu`/`PG-19` vs Llama/Mamba-2/RWKV | **Paper 2a** | Arquitetura soberana citada por `3, 5, 6` |
| Estudo externo `Qwen3-32B` (`Cauchy–Schwarz 2^E`, `FWHT-1024`, `Block-8` $8\times 8$ $\mathbf{L}\mathbf{D}\mathbf{L}^\top$, `INT4-B64 + COL_SPIKE_FP16`, Zero-STE Pass 2, `P_⊥CJK` + M2 Pro vs `llama.cpp`) | **Paper 2b** | Estudo isolado de quantização em checkpoint externo |
| Modelo $\mathcal{T}_{\mathrm{P3}}$, `W_fast` Woodbury $(\epsilon=0,\delta=0)$ + isolamento de sujeito, ChaCha20-Poly1305 + KEK off-FTL + `F_FULLFSYNC`, guarda `DualPH` + benchmarking adversarial de `Branch C` em IDS/envenenamento, álgebra `Lei 1` + DoS, `UNSW-NB15`/`CIC-IDS2017` + `libFuzzer` `100M+` | **Paper 3** | Base de segurança e unlearning citada por `5` |
| Integradores simpléticos/Lie-group `Cayley + 2-Slice Dekker + BW16 + Noble-8` em `N`-corpos/orbital/PDE | **Paper 4** | Trilha independente de computação científica |
| Agregação federada comutativa de precisão `SCache` + unlearning multi-tenant distribuído & GGM key trees | **Paper 5** | Sistemas distribuídos/segurança sobre `0.1 + 3` |
| Co-design Metal `bytesNoCopy`/ICB + CUDA WMMA + `SZR6 v3` 4D PDE & leis de Joule/banda | **Paper 6** | Arquitetura de sistemas e hardware sobre `2a/2b` |

2. **Suíte Reprodutível Própria por Paper:** Cada pasta `paperX_*/reproducibility/` segue exatamente o padrão inaugurado no Paper 1 (`Makefile`, `download_*.py` SHA-256, `bench_*_native.c`, `bench_*_competitors.py`, `generate_*_figures.py`, `requirements.txt`, `.gitignore`, zero Python dentro de `native/`).
3. **Gate Inviolável Pré-Submissão:** Nenhum paper da série avança para publicação sem **`3/3 VERDICT: CLEAN_ZERO_BUGS`** dos 3 pareceristas independentes (`Top-Venue Reproducibility Referee`, `Hostile Scientific Referee` e `Senior Editor`), conforme [scientific_publishing_gate.md](../.agents/skills/scar-native-engineering/references/scientific_publishing_gate.md).

---

## 5. Nota sobre Arquivos Legados em `paper_latex/`

Os rascunhos históricos na raiz `paper_latex/main.tex` e `paper_latex/public_data_paper/` (novembro/2026) são versões anteriores à separação da série e à consolidação soberana atual; permanecem preservados apenas para referência histórica e **não** devem ser submetidos diretamente. A trilha oficial de publicação segue as **9 trilhas independentes** estruturadas neste roadmap (`0, 0.1, 1/1b, 2a, 2b, 3, 4, 5, 6`).
