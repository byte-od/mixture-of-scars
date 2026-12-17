# Roadmap Canônico de Publicações — Ecossistema Nativo MoS + SCache + ScarCodec (`paper_latex/`)

> **Princípio Editorial Soberano:** Cada paper desta série possui **contribuição científica independente**, **escopo estritamente delimitado** (zero autoplágio ou duplicação de reivindicações), **reprodutibilidade em execução única** a partir de `native/` (zero Python/PyTorch/NumPy dentro do código produtivo) e aprovação obrigatória no **Gate de 3 Pareceristas Independentes (`3/3 VERDICT: CLEAN_ZERO_BUGS`)** definido em [scientific_publishing_gate.md](../.agents/skills/scar-native-engineering/references/scientific_publishing_gate.md).

---

## 1. Visão Geral da Série (5 Papers Independentes)

| ID | Diretório Alvo | Título / Escopo Central | Alvos (Venues / arXiv) | Status Atual |
| :--- | :--- | :--- | :--- | :--- |
| **Paper 0** | [`paper0_unified_mathematics/`](paper0_unified_mathematics/) | **Fundamentos Matemáticos & Operadores Unificados** (`2^E` Sterbenz–Dekker, `Gosset E8` + Zona Morta $\mathcal{H}_8$ / `E8-MultiShell`, Surrogate Ternário $C^5$, `Cayley–Woodbury`, `Behrens–Scharf` + `Branch C`, `Tsallis-1.5` Fenchel–Young, $\mathbb{F}_2$ CRC32 + Spans, Harmônicos Zero-Gaussianos + Auditoria Noble-8) | `math.NA` / `cs.IT` / `SIAM J. Sci. Comput.` / `IEEE TIT` | **PUBLICADO NO ZENODO (`10.5281/zenodo.25334547`, `3/3 CLEAN_ZERO_BUGS`, commit `9c35b04`)** |
| **Paper 0.1** | [`paper0_1_o1_streaming_engine/`](paper0_1_o1_streaming_engine/) | **Motor Nativo de Dados Contínuos/Massivos Ultra Leve com RAM Constante ($\mathcal{O}(1)$)** (`ScarPhysicalSCacheO1` $\Delta\text{bytes}=0$, Roda Dupla Biortogonal + `Tsallis-1.5`, drenagem `RRR` para `.uscar v2` `mmap`, apagamento `0x00` sub-ms, 14 streams / 22 arquivos SHA-256) | `cs.DB` / `cs.OS` / `VLDB` / `SIGMOD` / `SOSP` / `USENIX ATC` | **PUBLICADO NO ZENODO (`10.5281/zenodo.25308166`, `3/3 CLEAN_ZERO_BUGS`, commit `0a12018`)** |
| **Paper 1** | [`paper1_scientific_scarcodec/`](paper1_scientific_scarcodec/) | **Codec Científico / Física (`ScarCodec`)** (`SC2DSCAR v2/v3`, `SCARNDv1`, `SZR6 v2`, `ScarBlockViewV6` $\mathcal{O}(1)$, `ZERO_MASK`/`POPCNT_NANMASK`, `Behrens–Scharf` LIGO, 25 arquivos públicos 1992–2026) | `cs.DC` / `astro-ph.IM` / `ACM TOMS` / `SC` / `IEEE TPDS` | **PUBLICADO NO ZENODO (`10.5281/zenodo.25297999`, `3/3 CLEAN_ZERO_BUGS`, commit `eb455b7`)** |
| **Paper 2** | `paper2_sovereign_ai_mos/` *(planejado)* | **Arquitetura de IA Soberana Pós-Backprop (`MoS` + `SCache O(1)`)** (UTF-8 `ByteShock` + `F2 CSR`, `UVV(8,16)`, `Riemannian Muon`, `ATLS` auto-crescimento `Lean -> Titan`, `Tri-Compass` + `GoldenSlice`, `Frontier Scouts`, `PointScarFlow 3D`; + sub-trilha/apêndice PoC `Qwen3-32B` em `E8-MultiShell`) | `cs.LG` / `cs.AI` / `ICML` / `NeurIPS` / `ICLR` / `MLSys` | **Kernels C11/Metal/CUDA prontos; aguarda campanhas longas A100/H100 80GB e baselines LLM/SSM** |
| **Paper 3** | `paper3_native_cybersecurity/` *(planejado)* | **Cibersegurança Nativa Fail-Closed, Unlearning Verificável `< 1 ms` & Defesa em Streaming $\mathcal{O}(1)$** (`.uscar v2` GDPR `0x00` + crypto-shredding, detecção de intrusão/anomalias em RAM constante com `SCache` + `Branch C` anti-jamming/poisoning, abstenção epistêmica `0x00`, parsers/containers `mmap` Zero-Dep blindados) | `cs.CR` / `IEEE S&P` / `USENIX Security` / `CCS` / `NDSS` | **Primitivas nucleares prontas; requer benchmarks públicos de IDS/unlearning e campanha de fuzzing** |

---

## 2. Grafo de Dependências, Citações Cruzadas e Ordem Recomendada de Publicação

```mermaid
flowchart TD
    P1["Paper 1: Codec Científico / Física\n(PUBLICADO — 10.5281/zenodo.25297999)"]
    P0["Paper 0: Matemática Unificada\n(PUBLICADO — 10.5281/zenodo.25334547)"]
    P01["Paper 0.1: Motor Streaming RAM O(1)\n(PUBLICADO — 10.5281/zenodo.25308166)"]
    P2["Paper 2: Arquitetura de IA Soberana\n(PRÓXIMO — MoS + Titan 80GB / Qwen3 PoC)"]
    P3["Paper 3: Cibersegurança Fail-Closed\n(PRÓXIMO — Unlearning <1ms + IDS O(1) + Fuzzing)"]

    P0 -->|"fundamenta provas e cotas"| P01
    P0 -->|"fundamenta v2 / follow-up"| P1
    P0 -->|"fundamenta geometria e adjunto"| P2
    P0 -->|"fundamenta Branch C e 0x00"| P3
    P01 -->|"fornece engine de memória O(1)"| P2
    P01 -->|"fornece engine de fluxo e .uscar v2"| P3
    P1 -->|"comprova operadores em 25 arquivos reais"| P0
    P1 -->|"comprova parsers fail-closed e 0-dep"| P3
```

### Status Atual & Ordem Estratégica dos Próximos Passos
1. **[CONCLUÍDO — PUBLICADO] Paper 1 (`Codec Física`):** `DOI 10.5281/zenodo.25297999` (commit `eb455b7`, `3/3 CLEAN_ZERO_BUGS`, 25 arquivos públicos de observatórios 1992–2026).
2. **[CONCLUÍDO — PUBLICADO] Paper 0.1 (`Motor Streaming O(1)`):** `DOI 10.5281/zenodo.25308166` (commit `0a12018`, `3/3 CLEAN_ZERO_BUGS`, 14 streams / 22 arquivos SHA-256, $T = 10^7$ frames com $\Delta\text{RSS} = 0$).
3. **[CONCLUÍDO — PUBLICADO] Paper 0 (`Matemática Unificada`):** `DOI 10.5281/zenodo.25334547` (`3/3 CLEAN_ZERO_BUGS`, commit `9c35b04`, 8 teoremas + provas fechadas + 3 descobertas originais + 4 figuras vetoriais + suíte C11 `make reproduce`; upgrades `sqrt(7)-2` e `E8-MultiShell` já integrados em `native/` no commit `f5e5f0f`).
4. **[PRÓXIMA ESCOLHA ESTRATÉGICA — Paper 3 vs. Paper 2]:**
   - **Trilha Rápida 100% Local (sem fila de GPU 80GB) — Paper 3 (`Cibersegurança Fail-Closed`):** Pode ser executado imediatamente em CPU/macOS/Linux: adicionar crypto-shredding AEAD opcional em `.uscar v2`, rodar benchmark público de IDS (`UNSW-NB15` / `CIC-IDS2017`) + ataques MIA de unlearning + campanha `libFuzzer` nos containers `mmap`.
   - **Trilha de Maior Visibilidade em IA — Paper 2 (`Arquitetura de IA Soberana MoS + SCache`):** Divide-se em duas frentes complementares:
     - **Paper 2a (Treino Pós-Backprop do Zero):** requer campanha longa em **A100/H100 80GB** (`enwik8`/`TinyStories`/`FineWeb-Edu`, `Scar Lean -> Titan`, ablação dos 14 componentes + baselines Transformer/Mamba-2/RWKV).
     - **Paper 2b / PoC Local Imediata (`Qwen3-32B` em `E8-MultiShell` no Mac M2 Pro 16 GB):** roda 100% no seu Mac atual (usando a descoberta `E8-MultiShell` do Paper 0!) e gera impacto imediato em inferência local extrema.
   - **[CONCLUÍDO — commit `f5e5f0f`] Melhorias Cirúrgicas em `native/` oriundas do Paper 0:** fix `sqrt(7)-2` em `scar_noble8_kronecker_dither` e `E8-MultiShell` 0-ULP (`1.25 bpp`) já implementados em C11/SIMD, Metal e CUDA.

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

1. **Regra de Fronteira Limpa:** Cada resultado experimental principal aparece como contribuição primária em **um único paper**; os demais papers apenas citam o resultado publicado para contexto.
   - *Teoremas, cotas e estabilidade $2^E$/$E_8$/Cayley/Behrens–Scharf/Tsallis* $\to$ **Paper 0**.
   - *Engine de streaming contínuo $\Delta\text{bytes}=0$, latência p99, escala $10^7+$ e `.uscar v2` `mmap`* $\to$ **Paper 0.1**.
   - *Compressão científica 2D/3D/Zarr e 25 arquivos de observatórios/física* $\to$ **Paper 1**.
   - *Arquitetura neural pós-backprop `MoS + SCache`, treino `CUDA 80GB`, linguagem/3D e `Qwen3-32B` PoC* $\to$ **Paper 2**.
   - *Threat model, crypto-shredding + MIA unlearning, IDS em RAM constante, fuzzing e supply-chain fail-closed* $\to$ **Paper 3**.
2. **Suíte Reprodutível Própria por Paper:** Cada pasta `paperX_*/reproducibility/` segue exatamente o padrão inaugurado no Paper 1 (`Makefile`, `download_*.py` SHA-256, `bench_*_native.c`, `bench_*_competitors.py`, `generate_*_figures.py`, `requirements.txt`, `.gitignore`, zero Python dentro de `native/`).
3. **Gate Inviolável Pré-Submissão:** Nenhum paper da série avança para publicação sem **`3/3 VERDICT: CLEAN_ZERO_BUGS`** dos 3 pareceristas independentes (`Top-Venue Reproducibility Referee`, `Hostile Scientific Referee` e `Senior Editor`), conforme [scientific_publishing_gate.md](../.agents/skills/scar-native-engineering/references/scientific_publishing_gate.md).

---

## 5. Nota sobre Arquivos Legados em `paper_latex/`

Os rascunhos históricos na raiz `paper_latex/main.tex` e `paper_latex/public_data_paper/` (novembro/2026) são versões anteriores à separação da série e à consolidação soberana atual; permanecem preservados apenas para referência histórica e **não** devem ser submetidos diretamente. A trilha oficial de publicação segue os 5 papers estruturados neste roadmap, começando pelo [`paper1_scientific_scarcodec/`](paper1_scientific_scarcodec/).
