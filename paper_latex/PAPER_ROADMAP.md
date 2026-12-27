# Roadmap Canônico de Publicações — Ecossistema Nativo MoS + SCache + ScarCodec (`paper_latex/`)

> **Princípio Editorial Soberano:** Cada paper desta série possui **contribuição científica independente**, **escopo estritamente delimitado** (zero autoplágio ou duplicação de reivindicações), **reprodutibilidade em execução única** a partir de `native/` (zero Python/PyTorch/NumPy dentro do código produtivo) e aprovação obrigatória no **Gate de 3 Pareceristas Independentes (`3/3 VERDICT: CLEAN_ZERO_BUGS`)** definido em [scientific_publishing_gate.md](../.agents/skills/scar-native-engineering/references/scientific_publishing_gate.md).

---

## 1. Visão Geral da Série (10 Trilhas Independentes — 3 Publicadas + 7 em Evolução / 4 Fronteiras Teóricas A–D)

> **Atualização Pós-Exploração Matemática (13 Especialistas, `25/25` Micro-Experimentos C11):** A série foi amadurecida de 5 para **10 trilhas editoriais sem sobreposição**, separando rigorosamente **Paper 2a** (IA soberana pós-backprop do zero) de **Paper 2b** (estudo de operadores `Twisted-E8` & `SCache O(1)` sobre checkpoint externo `Qwen4-35B-A3B` / `Qwen3-32B`), registrando a extensão científica **Paper 1b** e inaugurando **4 fronteiras teóricas/sistêmicas independentes**: **Fronteira A (`Paper 4`)**, **Fronteira B (`Paper 6`)**, **Fronteira C (`Paper 5`)** e **Fronteira D (`Paper 7` — 4ª Fronteira Teórica: Unificação Termodinâmica de Bregman–Tsallis & Potenciais de Landau $\psi_{\tau,p}$)**.

| ID | Diretório Alvo | Título / Escopo Central | Alvos (Venues / arXiv) | Status Atual |
| :--- | :--- | :--- | :--- | :--- |
| **Paper 0** (`v2`) | [`paper0_unified_mathematics/`](paper0_unified_mathematics/) | **Fundamentos Matemáticos & Operadores Unificados** (`2^E` Sterbenz–Dekker + CLZ DAZ-imune + RNE $1+2^{-11}$, `Gosset E8` $\mathbb{Z}_2$ `-h_0` / `E8-MultiShell` embarcado + teto 1-esparso `3.0103 dB`, Surrogate Ternário $C^5\setminus C^6$ & $\psi_{\tau,\mathrm{hard}}'$ + Lema de Impossibilidade Polinomial, `Cayley–Woodbury` bypass `S_t > 10^4` + Strang vs Lie–Trotter, `Behrens–Scharf` igualdade espectral exata $\|B_m(\lambda)\|_2^2$ + ridge MMSE $\lambda_m^*$, `Tsallis-1.5` bracket $m_{\max}$ + Newton ativo + identidade Bregman com folga dual $[\lambda^*-z_y]_+$ + cota Top-1 `0.39052429`, $\mathbb{F}_2$ CRC32 + corolário de maleabilidade $L \ge 5\text{ B}$, `Noble-8` 128-bit Split-Modular & fronteira $d=4^m$ $\mathbb{Z}_4$-Kerdock MUBs) | `math.NA` / `cs.IT` / `SIAM J. Sci. Comput.` / `IEEE TIT` | **v1 PUBLICADO (`10.5281/zenodo.25334547`, `9c35b04`); v2 endurecido sobre `native/` (`d516e12`) com revisão cega pré/pós** |
| **Paper 0.1** (+ `v2`) | [`paper0_1_o1_streaming_engine/`](paper0_1_o1_streaming_engine/) | **Motor Nativo de Dados Contínuos/Massivos Ultra Leve com RAM Constante ($\mathcal{O}(1)$)** (`ScarPhysicalSCacheO1` $\Delta\text{bytes}=0$, `Thm P0.1-1..3`: retenção Grassmanniana, híbrido `FD+SCache` com promoção coerente `B_cand`, Tikhonov por slot $\lambda_i^*$, downdate Schur $\mathcal{O}(M^2)$, árvore $\sqrt{B}$ $E_8$ em `.uscar v2`, fix Metal `Dw > 4096`, `NAB`/`SMD`/`MIT-BIH` $10^7\text{--}10^8$) | `cs.DB` / `cs.OS` / `VLDB` / `SIGMOD` / `SOSP` / `USENIX ATC` | **PUBLICADO NO ZENODO (`10.5281/zenodo.25308166`, `3/3 CLEAN_ZERO_BUGS`, commit `0a12018`); Extensão Journal `v2` mapeada** |
| **Paper 1** / **1b** | [`paper1_scientific_scarcodec/`](paper1_scientific_scarcodec/) | **Codec Científico / Física (`ScarCodec`)** (`SC2DSCAR v2/v3`, `SCARNDv1`, `SZR6 v2`, `ScarBlockViewV6` $\mathcal{O}(1)$, `ZERO_MASK`/`POPCNT_NANMASK`, `Behrens–Scharf` LIGO, 25 arquivos públicos 1992–2026) · **Extensão 1b:** `Branch C` 2-estágios (Spatial-Sign + MP $q_{25}$ + TW), `SCARNDv1` SVD Multi-Probe `FWHT` coprimo + `POPCNT_NANMASK` 3D + `W-SVD`, `Masked Block-8 LDLQ + E8-MS` (`+3.71 dB` em FOV 50%) e família **`Twisted-E8` (`codec_mode 3/4/5`: `Twisted Dual-E8`, `Race-4×Rot`, `Twisted Triple-E8`)** (`+2,5..+7,2 dB` PSNR sobre `D4_VQ4` pós-FWHT em `9,8×–14×` sobre FP32 com computação no domínio comprimido em 1 LUT `2 KiB`) | `cs.DC` / `astro-ph.IM` / `ACM TOMS` / `SC` / `IEEE TPDS` | **PUBLICADO NO ZENODO (`10.5281/zenodo.25297999`, `3/3 CLEAN_ZERO_BUGS`, commit `eb455b7`); Paper 1b planejado** |
| **Paper 2a** | `paper2a_sovereign_ai_mos/` *(planejado)* | **Arquitetura de IA Soberana Pós-Backprop (`MoS` + `SCache O(1)`)** (UTF-8 `ByteShock` + `F2 CSR`, `UVV(8,16)`, `Riemannian Muon`, `Chunkwise WY` gauge contrativo + replay, `MoS` Dual-Cone `FWHT` + `Sinkhorn-Perm`, adjunto Clarke `m_8`, ponte empírica `L_FY -> bpb_eps` sem Softmax, `V1` escala-invariante, `PPMI-1.5` alternado, `PointScarFlow 3D` Polar $\mathbb{R}_+\times S^2$, `ATLS` `Lean -> Titan` + **8º Eixo Isométrico de Resolução Cristalina `Twisted-E8` `0.0-ULP` via `0x00`** com currículo grosso$\to$fino e Matryoshka reversa) | `cs.LG` / `cs.AI` / `ICML` / `NeurIPS` / `ICLR` | **Waves 1–5 concluídas e certificadas (`c5e4c99`/`d516e12`, `sm_80/89/120`); campanha longa G4 96 GiB em andamento** |
| **Paper 2b** | `paper2b_qwen3_e8_operators/` *(planejado)* | **Estudo Extremo de Operadores & `SCache O(1)` em Checkpoint Externo (`Qwen4-35B-A3B` / `Qwen3-32B`)** (**2 Invenções Publicáveis sobre 1 LUT `2 KiB` de `Gosset E8` + Dualidade Ortogonal $Q^\top x$:** *Weyl-Broken Twisted Residual $E_8$* + *Angular-Race Multi-Coset $E_8$ `Race-4×Rot`*, com **Ledoit–Wolf + trava espectral `max_fb_energy` em `Block-8 LDLQ`** recuperando `+9 dB W-SNR` contra colapso no espaço nulo; `Apex Backbone` `RAW_FP16` com `embed_tokens` streamed `4 KiB`, `SwiGLU D_e` `0.0-ULP`, `FWHT_WIDE`, destilação `Tsallis-1.5` sem STE e inferência Apple Metal Zero-Copy em Mac 16 GB `5,06–5,12 GiB` Peak RSS / `0` swap / `128K` `SCache O(1)`) | `cs.LG` / `cs.AR` / `MLSys` / `ICLR` / `ICML` | **PoC `Qwen4-35B-SCache` + Reconversão `Apex v2` CONCLUÍDAS AO VIVO (`Triple-E8 Distilled` `15,74 GiB`: `FullCos 0,868 / Top1000 0,959` = `99,6%` do `Apex INT4` `19,49 GiB` com `+948` slots S3-FIFO; `Race-4 Distilled` `12,93 GiB`: `Top1000 0,932`, `93,1%` hit rate, `4,9 tok/s`, `5,06 GiB` RSS, `0 swaps`); pronto para redação; estritamente separado do Paper 2a** |
| **Paper 3** | `paper3_native_cybersecurity/` *(planejado)* | **Cibersegurança Nativa Fail-Closed, Unlearning Exato & Defesa em Streaming $\mathcal{O}(1)$** (`W_fast` de Precisão Woodbury comutativa `0.00%` dano colateral + isolamento por sujeito, envelope `CRC32` + ChaCha20-Poly1305 AEAD + KEK off-FTL ratcheted + `F_FULLFSYNC`, guarda anti-Boiling-Frog `DualPH` `0.0%` FP, `Branch C` em IDS `UNSW-NB15`/`CIC-IDS2017` + `libFuzzer` `100M+`) | `cs.CR` / `IEEE S&P` / `USENIX Security` / `CCS` / `NDSS` | **Ataques e defesas provados em micro-experimentos C11; pronto para implementação local e benchmarks IDS/fuzzing** |
| **Paper 4** *(Fronteira A)* | `paper4_symplectic_crystal_integrators/` *(novo)* | **Integradores Simpléticos e Cristalográficos em Precisão Finita** (`Cayley–Woodbury` Strang adaptativo + bypass $2r$ + `2-Slice FP16 Dekker` preservando $\widehat{\Omega}^\top=-\widehat{\Omega}$ exata + `E8 ⊕ E8` / `BW16` + `Noble-8` 128-bit em N-corpos, órbitas e PDEs; erro `2.378e-6` vs `22.98%` do RK4 em 10k passos — **`96.600×` melhor**) | `math.NA` / `SIAM J. Sci. Comput.` / `J. Comput. Phys.` / `ACM TOMS` | **Fronteira A aberta e validada em C11 (`vis_calc Exp 3`)** |
| **Paper 5** *(Fronteira C)* | `paper5_federated_scache_unlearning/` *(novo)* | **`SCache` Federado Zero-Copy & Unlearning Multi-Tenant Verificável** (Fusão federada comutativa exata $A_{\mathrm{global}}^{-1}=(\lambda I+\sum_k B_k)^{-1}$ sem troca de dados crus ou gradientes + subtração distribuída de Woodbury + árvore de chaves ponturáveis GGM + AEAD `.uscar v2` + `DualPH` distribuído) | `cs.CR` / `cs.DC` / `ACM CCS` / `PODC` / `NSDI` / `EuroSys` | **Fronteira C aberta sobre a comutatividade exata de `Paper 0.1 + Paper 3`** |
| **Paper 6** *(Fronteira B)* | `paper6_unified_memory_codesign/` *(novo)* | **Co-Design Hardware-Nativo em Memória Unificada & `SZR6 v3` 4D** (Apple Silicon `MTLBuffer bytesNoCopy` multi-janela $\le 4$ + `MTLIndirectCommandBuffer` para `F2 CSR`/`G0/S1/S2` + streaming SRAM por SIMD-group de `.uscar v2` para `Dw > 4096` + CUDA `Dekker-WMMA` Zero-Sync + extensões `SZR6 v3` para cubos 4D de PDEs + leis de Joule/token e banda) | `cs.AR` / `ISCA` / `ASPLOS` / `MICRO` / `MLSys` | **Fronteira B aberta sobre `Paper 2a/2b` e `native/src/{metal,cuda}`** |
| **Paper 7** *(Fronteira D — 4ª Fronteira Teórica)* | `paper7_bregman_tsallis_thermodynamics/` *(novo)* | **Unificação Termodinâmica de Bregman–Tsallis Generalizada & Paisagens de Potenciais de Landau $\psi_{\tau,p}$** (Geometria da informação de Amari para $\alpha \in (1, 2]$ e dualidade conjugada $(q, q') = (3/2, 1/2)$ com `PPMI-1.5` Hellinger $\le 4$, energia livre de Helmholtz não-extensiva $\mathcal{F}_\alpha$, decomposição exata de folga dual Fenchel–Young/Bregman, leis gerais de calibração Top-1/Top-$k$, transições de fase de suporte esparso e hierarquia de potenciais racionais ímpares $\psi_{\tau,p} \in C^{2p-1}\setminus C^{2p}$ sob amostragem QMC 128-bit) | `math.PR` / `cs.IT` / `IEEE TIT` / `JMLR` / `Ann. Stat.` | **4ª Fronteira Teórica (Fronteira D) registrada em 2 níveis: caso concreto $(\alpha=1.5, p=3)$ verificado em Paper 0 v2 (`0.39052429`) + ponte empírica em Paper 2a; teoria geral $(\alpha, p)$ reservada ao Paper 7** |

---

## 2. Grafo de Dependências, Citações Cruzadas e Ordem Recomendada de Publicação

```mermaid
flowchart TD
    P0["Paper 0 (+v2): Matemática Unificada\n(PUBLICADO — 10.5281/zenodo.25334547)"]
    P01["Paper 0.1 (+v2): Motor Streaming RAM O(1)\n(PUBLICADO — 10.5281/zenodo.25308166)"]
    P1["Paper 1 / 1b: Codec Científico / Física\n(PUBLICADO — 10.5281/zenodo.25297999)"]
    P2a["Paper 2a: IA Soberana Pós-Backprop\n(EM CURSO — MoS + Titan Wave 5 / G4)"]
    P2b["Paper 2b: Operadores em Qwen4-35B-A3B\n(PoC APEX v2 CONCLUÍDA — Twisted-E8 + SCache O(1))"]
    P3["Paper 3: Cibersegurança Fail-Closed\n(PRÓXIMO — Woodbury + AEAD + DualPH)"]
    P4["Paper 4: Integradores Simpléticos\n(FRONTEIRA A — Cayley + Dekker)"]
    P5["Paper 5: SCache Federado & Unlearning\n(FRONTEIRA C — Comutativo)"]
    P6["Paper 6: Hardware Unified-Memory & 4D\n(FRONTEIRA B — Metal/CUDA/SZR6 v3)"]
    P7["Paper 7: Termodinâmica Bregman-Tsallis\n(FRONTEIRA D — 4ª Fronteira Teórica)"]

    P0 -->|"provas e operadores"| P01
    P0 -->|"v2 e Branch C / E8-MS"| P1
    P0 -->|"geometria, WY e adjunto"| P2a
    P0 -->|"Cauchy-Schwarz 2^E e Block-8"| P2b
    P0 -->|"Branch C, 0x00 e CRC32"| P3
    P0 -->|"Cayley + Dekker + Noble-8"| P4
    P0 -->|"caso concreto (1.5, 3)"| P7
    P01 -->|"engine SCache O(1)"| P2a
    P01 -->|"engine .uscar v2"| P3
    P01 -->|"memória O(1) distribuída"| P5
    P3 -->|"Woodbury + AEAD + DualPH"| P5
    P2a -->|"despacho indireto e WMMA"| P6
    P2a -->|"acoplamento PPMI-1.5 / bpb_eps"| P7
    P2b -->|"multi-janela bytesNoCopy"| P6
    P1 -->|"SZR6 v2 -> v3 4D"| P6
```

### Status Atual & Ordem Estratégica dos Próximos Passos
1. **[CONCLUÍDO — PUBLICADO] Paper 1 (`Codec Física`):** `DOI 10.5281/zenodo.25297999` (commit `eb455b7`, `3/3 CLEAN_ZERO_BUGS`, 25 arquivos públicos 1992–2026).
2. **[CONCLUÍDO — PUBLICADO] Paper 0.1 (`Motor Streaming O(1)`):** `DOI 10.5281/zenodo.25308166` (commit `0a12018`, `3/3 CLEAN_ZERO_BUGS`, 14 streams / 22 arquivos SHA-256, $T = 10^7$ frames com $\Delta\text{RSS} = 0$).
3. **[CONCLUÍDO v1 -> EVOLUINDO PARA v2] Paper 0 (`Matemática Unificada`):** `v1` publicado no Zenodo (`10.5281/zenodo.25334547`, `9c35b04`); **v2** incorpora integralmente as correções e teoremas fechados da Wave 5 + exploração matemática (`DAZ-CLZ`, `E8-MultiShell` embarcado + assimetria `-h_0` + teto 1-esparso `3.0103 dB`, $C^5\setminus C^6$ + impossibilidade polinomial + $\psi_{\tau,\mathrm{hard}}'$, bypass `Cayley` `S_t > 10^4`, igualdade espectral exata $\|B_m(\lambda)\|_2^2$ + $\lambda_m^*$, `Tsallis-1.5` bracket $m_{\max}$ + Newton ativo + identidade Bregman com folga dual $[\lambda^*-z_y]_+$ + cota Top-1 `0.39052429`, maleabilidade $\mathbb{F}_2$ CRC32 $L \ge 5\text{ B}$ e `Noble-8` 128-bit Split-Modular 24-primos).
4. **[CONCLUÍDA — Wave 5 (`c5e4c99`/`d516e12`)] + Campanha Longa G4 96 GiB (`Paper 2a`):**
   - Aplicadas e certificadas em `native/` (`sm_80`/`sm_89`/`sm_120` + Apple Metal + C99) as correções matemáticas de alto impacto do Titan; treino longo em execução na Blackwell G4 (`sm_120`, 96 GiB).
5. **[PRÓXIMAS TRILHAS PARALELAS] Paper 2b (`Qwen4-35B-A3B Apex v2` pronto para redação), Paper 3 (`Cibersegurança` 100% local) e 4 Fronteiras (`Papers 4, 5, 6, 7`):**
   - **Paper 3:** implementar `W_fast` Woodbury (`0.00%` colateral), ChaCha20-Poly1305 AEAD + KEK off-FTL + `F_FULLFSYNC` e guarda `DualPH`, rodando `UNSW-NB15`/`CIC-IDS2017` e `libFuzzer` `100M+`.
   - **Paper 2b:** PoC `Qwen4-35B-A3B` (`Apex v2` `Triple-E8 Distilled` `15,74 GiB`, `Race-4 Distilled` `12,93 GiB`, `Apex INT4` `19,49 GiB`, Mac M2 16 GB `5,06–5,12 GiB` RSS / `0` swap / `128K` `SCache O(1)`) **concluída ao vivo** — pronta para consolidação editorial e eventual comparação adicional contra `llama.cpp`.
   - **Papers 4, 5, 6 e 7 (Fronteiras A, C, B e D):** executar benchmarks dedicados de integração simplética (`Paper 4`), agregação federada comutativa (`Paper 5`), co-design hardware Apple Silicon/CUDA + `SZR6 v3` 4D (`Paper 6`) e a teoria geral $(\alpha \in (1,2], p \ge 3)$ de termodinâmica Bregman–Tsallis & potenciais de Landau (`Paper 7`, 4ª Fronteira Teórica).

---

## 3. Detalhamento Técnico, Provas Já Existentes vs. Gaps por Paper

### Paper 0 — Fundamentos Matemáticos & Operadores Unificados
- **Tese central:** Um conjunto mínimo de operadores numéricos exatos em ponto flutuante ($2^E$ Sterbenz–Dekker, reticulados ótimos $E_8$/$D_4$, cicatrizes ternárias $C^5\setminus C^6$ racionais, fluxo simplético reversível de Cayley–Woodbury, projeção oblíqua de Behrens–Scharf, geometria `Tsallis-1.5` Fenchel–Young e quadros harmônicos Zero-Gaussianos) unifica compressão científica, memória de fluxo $\mathcal{O}(1)$ e aprendizado sem autograd.
- **Já implementado e validado em `native/`:**
  - Splitting exato $2^E$ + emulação `uint64` `0-ULP` (imune a FTZ em GPU FP32) e `Dekker` double-single (`scar_math_2e_core.inc`, `scar_math_2e.h`, `scar_operator_core.c`).
  - `Gosset E8` Conway–Sloane $\mathcal{O}(8)$ + `D4/F4` 249-codeword + `FWHT-64` Rademacher.
  - Teorema da Zona Morta de $H_8$ (`225/240 = 93,75%` dos raios fora de $H_8$, assimetria antipodal `-h_0` e teto 1-esparso universal `3.0103 dB`) e solução diádica 0-ULP embarcada `E8-MultiShell` (`scar_core_conway_sloane_encode_vec8_ms`, `{0.50, 0.8125, 1.125, 1.625} ∪ {0}`, `240/240` cones com simetria $\mathbb{Z}_2$ exata e ganho SQNR verificado no `Paper 0 v2` de `+0.77` a `+2.54 dB`).
  - Fluxo simplético reversível `Cayley–Woodbury` (`Schur 2×2` + Strang), pullback tangente Riemanniano $\langle \nabla_w, w \rangle = 0$ e `Riemannian Muon`.
  - Projetor oblíquo de `Behrens–Scharf` com cota $\|P_{\mathrm{BS}}\|_2^2 \le 1/\sin^2\theta_{\min}$ e `Branch C` ($U_S^\perp$ + limiar Marchenko–Pastur com $\|P_{\mathrm{Branch\,C}}\|_2 = 1.00$).
  - Subespaço nulo Kalman `Block-64` (`V1`), `GoldenSlice` ($P_{\perp\text{lang}}$), perda Fenchel–Young `Tsallis-1.5` exata ($L_{\text{FY}} \ge 0$) e quadros harmônicos determinísticos Zero-Gaussianos (`GF(8)` MUB, Fresnel + MGS2 QR, `Noble-8 QMC`).
- **Status v1 -> v2:** `v1` publicado no Zenodo (`10.5281/zenodo.25334547`, `9c35b04`, 8 teoremas + suíte C11 `make reproduce`); **`v2`** sincroniza integralmente o manuscrito e `bench_paper0_math.c` com a base `native/` (`d516e12`: `scar_core_clz32` DAZ-imune, `scar_core_conway_sloane_encode_vec8_ms` embarcado, `scar_rational_c1_ternary_psi_prime_hardened`, bypass `Cayley` `S_t > 10^4` e `scar_noble8_kronecker_dither` 128-bit Split-Modular 24-primos) e incorpora as melhorias teóricas fechadas (assimetria `-h_0` + teto 1-esparso `3.0103 dB`, impossibilidade polinomial ímpar, igualdade espectral exata $\|B_m(\lambda)\|_2^2$ + $\lambda_m^*$, identidade Bregman–Tsallis-1.5 com folga dual $[\lambda^*-z_y]_+$ + cota Top-1 `0.39052429`, maleabilidade $\mathbb{F}_2$ CRC32 $L \ge 5\text{ B}$).
- **Fronteira de escopo:** Sem benchmarks extensos de observatórios (`Paper 1`), sem sistemas de streaming em produção (`Paper 0.1`), sem treino LLM completo (`Paper 2a`), e sem generalização $(\alpha \in (1,2], p \ge 3)$ de geometria da informação (`Paper 7` / Fronteira D).

---

### Paper 0.1 — Motor Nativo de Dados Contínuos/Massivos Ultra Leve com RAM Constante ($\mathcal{O}(1)$)
- **Tese central:** É possível ingerir, indexar, recordar anomalias raras e drenar fluxos contínuos massivos ($T \to \infty$, dezenas de milhões de frames/eventos) com **crescimento estritamente nulo de RAM ($\partial M / \partial T \equiv 0$, $\Delta\text{bytes} = 0$)**, latência determinística sub-microssegundo/microssegundo sem GC/alocação dinâmica, persistência `mmap` zero-copy em cartuchos `.uscar v2` com `CRC32` incremental $\text{GF}(2)$ e apagamento cirúrgico `0x00` em `< 100 µs`.
- **Já implementado e validado em `native/`:**
  - `ScarPhysicalSCacheO1` com fórmula fechada de arena 64B-alinhada $M(C, K)$ e zero `malloc` em `ingest`/`recall` (`scar_scientific_scache_proj.c`).
  - Roda Dupla Biortogonal Cholesky + recuperação esparsa `Tsallis-1.5` (`Entmax-1.5`) + drenagem online `RRR` (Woodbury) para `.uscar v2` (`scar_uscar_v2.c`).
  - Apagamento `0x00` em RAM `mmap` com `CRC32` $\text{GF}(2)$ verificado em mediana `49.0 µs` (IQR `2.0 µs`).
  - Varredura `Chunkwise WY` em SRAM (`scache_uscar_rrr.cu`) + teste de horizonte `50,000` frames (`SCache 4/4` vs. `Ring-512 0/4`) e dados reais (`PhysioNet EEG`, `MIT-BIH 119`, `NASA Shuttle`).
- **Status v1 -> Extensão Journal `v2`:** `v1` publicado no Zenodo (`10.5281/zenodo.25308166`, commit `0a12018`, `3/3 CLEAN_ZERO_BUGS`, 14 streams / 22 arquivos SHA-256, $T = 10^7$ com $\Delta\text{RSS} = 0$). **Extensão Journal `v2` mapeada:**
  1. `Thm P0.1-1..3`: retenção Grassmanniana, híbrido `FD + SCache` com promoção coerente `B_cand` + utilidade log-hit, Tikhonov por slot $\lambda_i^*$, downdate Schur–Woodbury $\mathcal{O}(M^2)$, árvore $\sqrt{B}$ $E_8$ em `.uscar v2` + `layout_epoch`, e fix Metal `Dw > 4096` (já embarcado em `native/` na Wave 5).
  2. Expansão de horizonte massivo para $T = 10^8$ eventos e corpora contínuos multi-GB (`NAB`, `SMD`, `SMAP/MSL`), preservando a fronteira de escopo contra `Paper 1` (codec científico) e `Paper 3` (segurança/AEAD).

---

### Paper 1 — Codec Científico / Física (`ScarCodec`)
- **Status:** **CONCLUÍDO E PUBLICADO NO ZENODO (`10.5281/zenodo.25297999`, `3/3 VERDICT: CLEAN_ZERO_BUGS`, commit `eb455b7`).**
- **Diretório & Pacote:** [`paper1_scientific_scarcodec/`](paper1_scientific_scarcodec/) + suíte [`reproducibility/`](paper1_scientific_scarcodec/reproducibility/) + 4 figuras vetoriais integradas + 4 figuras suplementares em [`figures_all25_standalone/`](paper1_scientific_scarcodec/figures_all25_standalone/).
- **Status de publicação:** Publicado no Zenodo (`10.5281/zenodo.25297999`, v4.0.0, commit `eb455b7`, `3/3 CLEAN_ZERO_BUGS`). Próximo passo editorial: submissão ao arXiv (`cs.DC` / `astro-ph.IM`) e/ou venue alvo (`ACM TOMS` / `SC` / `IEEE TPDS`).
- **Backlog para Paper 1b / Extensão de Journal:**
  - `POPCNT_NANMASK` nativo 3D em `SCARNDv1` (eliminando necessidade de máscara FOV externa em JWST MRS 3D).
  - `W-SVD` (SVD ponderado por incerteza) + SVD randomizado multi-probe `FWHT` coprimo em `SCARNDv1` para superar o gargalo $\mathcal{O}(D_0^3)$ (`0.89 MB/s` em `D0=544`).
  - `Masked Block-8 LDLQ + E8-MultiShell` (`SC2DSCAR v3`) e família **`Twisted-E8` (`codec_mode 3/4/5`: `Twisted Dual-E8` `16 B` payload / `18 B/blk64`, `Race-4×Rot` `18 B` payload / `20 B/blk64`, `Twisted Triple-E8` `24 B` payload / `26 B/blk64` com `+2 B` escala FP16)** em `SC2DSCAR v2/v3` & `SZR6 v2`, fechando o abismo `1,50 -> 4,25 bpw` (`+2,5..+7,2 dB` PSNR sobre `D4_VQ4` pós-FWHT na faixa `9,8×–14×` sobre FP32, mantendo computação direta no domínio comprimido sobre 1 LUT `2 KiB`).
  - `Branch C` em 2 estágios para condicionamento interferométrico robusto sob contaminação extrema.
  - Execução e `compute-sanitizer` (`memcheck` + `racecheck`) nos kernels CUDA de encode 2D/3D em hardware real + codificador de entropia leve opcional (sem terceiros) para regimes $0$-ULP e strict-$L_\infty$.

---

### Paper 2a — Arquitetura de IA Soberana Pós-Backprop (`MoS` + `SCache O(1)`)
- **Tese central:** Uma arquitetura de modelagem de sequências e geração 100% pós-backprop (zero autograd, zero tape $\mathcal{O}(L\cdot T)$, zero KV-Cache linear, zero BPE/Softmax, zero inicialização Gaussiana) capaz de treinar em `CUDA 80GB` (`UVV(8,16)` + `Cayley–Woodbury` reverso + `Reverse Chunkwise WY` + `Riemannian Muon` + `ATLS`), crescer isometricamente (`Lean -> Titan`, `logit_cos = 1.0`), rodar inferência zero-copy em Apple Metal e operar em streaming contínuo $\mathcal{O}(1)$ com abstenção epistêmica `0x00` e especulação `VirtualGhostJumpDelta` auditada por Autômato de Sufixos $\mathcal{O}(N)$.
- **Já implementado e validado em `native/`:**
  - Todos os 14 componentes canônicos (`AGENTS.md §4.2`), Waves 1–5 certificadas (`c5e4c99`/`d516e12`, `sm_80`/`sm_89`/`sm_120` + Metal Zero-Copy + C99), kernels `2-Slice FP16 Dekker-WMMA`, `Zero-Sync` 100%, avaliação canônica `Tsallis-1.5` Fenchel–Young, paridade `CUDA <-> Metal Zero-Copy` (`160/160` byte-exact), expansão isométrica 7-eixos (`scar_expand_isometric`), `SCache_dB == 0` até `T = 200,000` e campanha longa ativa na Blackwell G4 96 GiB (`B=80, T=1024`).
- **Gaps obrigatórios antes da submissão (`Paper 2a`):**
  1. **Campanhas longas de treino em GPU 80–96 GiB:** convergência completa `Scar Lean -> Titan` (`D=1536`, `179 MiB`) em corpus público padrão de linguagem em bytes (`enwik8`/`enwik9`, `FineWeb-Edu`, `PG-19`, além de `TinyStories`), reportando curvas de `Tsallis-1.5` Fenchel–Young (citando `Paper 0 v2` Thm 6) e a ponte empírica `bpb_eps` sem Softmax para comparação justa com baselines.
  2. **Baselines abertos sob mesmo orçamento de FLOPs/tokens:** Transformer moderno (Llama-style + FlashAttention), SSM linear (`Mamba-2`), `RWKV-6/7` e `xLSTM` — mostrando honestamente onde `MoS + SCache` ganha e onde Transformers com KV-Cache exato ainda lideram.
  3. **Ablação completa dos 14 componentes + `PointScarFlow 3D`:** isolar ganho marginal de `F2 CSR`, `UVV(8,16)`, `V1` escala-invariante, `GoldenSlice`, `ATLS`, `Frontier Scouts`, `PPMI-1.5` alternado e `E8-MultiShell`.

### Paper 2b — Estudo Extremo de Operadores `Twisted-E8` & `SCache O(1)` em Checkpoint Externo (`Qwen4-35B-A3B` / `Qwen3-32B`)
- **Separação estrita do Paper 2a:** Trilha independente (`MLSys`/`ICLR`/`ICML`) focada exclusivamente em operadores de quantização/memória sobre pesos abertos externos (destaque para a PoC **`Qwen4-35B-A3B`** rodando em MacBook M2 16 GB **`5,06–5,12 GiB` Peak RSS** / `0` swap / `128K` `SCache O(1)` + `.uscar v2`), sem reivindicar treino pós-backprop do zero do host externo.
- **2 Invenções Centrais Publicáveis (ambas sobre 1 única LUT `2 KiB` de `Gosset E8` + Dualidade Ortogonal $Q^\top x$ em `prep_tiles`):**
  1. **Weyl-Broken Twisted Residual $E_8$ (`Twisted Dual-E8` / `Twisted Triple-E8`):** quebra de simetria do grupo de Weyl $W(E_8)$ na 2ª/3ª folha via $Q \notin W(E_8)$ (`Uniform3+SignMask` Givens `O(8)`) + ganhos diádicos exatos $\rho_1 = 0,5625, \rho_2 = 0,3125$ + Beam-16 + **Ledoit–Wolf + trava espectral `max_fb_energy = 0,50` no `Block-8 LDLQ`** (eliminando colapso de espaço nulo em Hessianas de experts com poucos tokens: `W-SNR` sobe de `6,52 dB` para **`15,57 dB`** com `H-SNR 16,7–18,7 dB`), atingindo ao vivo em **`Qwen4-35B-A3B` (`Apex v2 Triple-E8 Distilled`, `15,74 GiB`, `3,00 bpw` payload + `0,25 bpw` escala FP16 = `3,25 bpw`, `40/40` camadas Stage-2A)** **`FullCos = 0,8678 / Top1000 = 0,9586` (`4/4 Top1`, `98,5%` / `99,6%` do `Apex v2 INT4` `19,49 GiB` com `-3,75 GiB` disco, `+948` slots S3-FIFO [`4.099`], `hit_rate = 82–90%`, `5,09 GiB` Peak RSS e `0 swaps`)**;
  2. **Angular-Race Multi-Coset $E_8$ (`Race-4×Rot` & `JOINT_RACE4_E8`) + Construction-A `E8H` (`E8H_12B` / `HOLO4_E8H_14B`, Onda U2B):** exploração da concentração de medida em $S^7$ (`93,75%` angular vs `6,25%` radial) investindo `2 bits/octad` (`1 uint16/blk64`, `20 B/blk64` 4B-alinhado) num torneio entre 4 orientações rotacionadas (`960` direções finas), atingindo ao vivo em **`Apex v2 Race-4 Distilled` (`12,93 GiB`, `2,25 bpw` payload + `0,25 bpw` escala FP16 = `2,50 bpw`, `40/40` camadas Stage-2A)** **`W-SNR 11,46 dB / H-SNR 12,6–14,5 dB`**, **`Top1000 = 0,9322` (`4/4 Top1`)**, **`5.294` slots S3-FIFO (`>51,7%` dos 10.240 experts residentes em RAM no Mac 16 GB, `hit_rate = 87–93,1%`)**, **`4,6–4,9 tok/s` decode / até `13,1 tok/s` prefill**, `5,06 GiB` Peak RSS e `0 swaps`; complementado na Onda U2B pelos modos `SC2DSCAR v2` **`JOINT_RACE4_E8` (`mode 6`, pares co-rotacionados em 4 planos `Q_m^T x`)**, **`E8H_12B` (`mode 7`, `1,531 bpw` c/ `SCALE_TILE512`)** e **`HOLO4_E8H_14B` (`mode 8`, `1,781 bpw` c/ `SCALE_TILE512`)** sobre `RM(1,3)` Extended Hamming `[8,4,4]` + `255` órbitas ciclicamente balanceadas (`0,693%` anisotropia) e extensão de Apple7+ `simdgroup_matrix` SGM para todos os 9 codecs (`21.616 B <= 21.840 B`, `3 TGs/core` no M2, elevando ao vivo `Triple-E8 Distilled` para **`FullCos = 0,8699 / Top1000 = 0,9593`** com `0` regressões). *(Comparado ao `Apex v2 INT4` `19,49 GiB` [`FullCos 0,8809 / Top1000 0,9628`], a saturação `+0,011 FullCos / +0,0035 Top1000` para `+6 dB` nos experts comprova empiricamente que `Triple-E8 Distilled` atinge o teto prático de fidelidade do motor soberano pós-Transformer.)*

---

### Paper 3 — Cibersegurança Nativa Fail-Closed, Unlearning Verificável `< 1 ms` & Defesa em Streaming $\mathcal{O}(1)$
- **Tese central:** Propriedades de arquitetura nativa de baixo nível — zero dependências de terceiros, parsers/containers `mmap` verificados contra sobreposição e corrupção (`Lei 1` + `CRC32` + `O_EXCL`), memória episódica modular com apagamento cirúrgico verificável `< 1 ms`, projeção cega `Branch C` contra interferência/envenenamento e abstenção epistêmica `0x00` — formam uma pilha de defesa unificada para sistemas críticos de IA e telemetria.
- **Já implementado e validado em `native/`:**
  - `.uscar v2` `uscar_v2_wipe_gdpr_0x00` em `49.0 µs` (mediana RAM `mmap`) com `CRC32` incremental $\text{GF}(2)$ e verificação exata `0x00_ooc = EXACT`.
  - `Branch C` blind oblique projection com ganho de vazamento $\le 1.0000\times$ e ganho térmico $= 1.00\times$ sob contaminação `100×` (rejeição fail-closed sem explodir variância).
  - `ScarPhysicalSCacheO1` ($\Delta\text{bytes} = 0$, imune a ataques de exaustão de RAM/OOM por janelas infinitas ou *sponge inputs*).
  - Zero dependências compartilhadas de terceiros (`otool -L` / `ldd` `8/8` limpos), `20/20` gates adversariais (`47,214` asserções sob `ASan+UBSan+alignment+-Werror`), parsers fail-closed (FITS 4.0 MEF `MEF-1..16`, `scar_spans64_verify_disjoint`, `O_EXCL` anti-symlink/TOCTOU), em contraste direto com falhas reais de bibliotecas de mercado (ex.: `SPERR 0.8.5` abortando com `SIGABRT` em `NaN`).
- **Gaps obrigatórios antes da submissão:**
  1. **Unlearning verificável end-to-end (GDPR / LGPD) + Mídia Física:** implementar downdate comutativo `W_fast` Woodbury (`0.00%` colateral, $(\epsilon=0,\delta=0)$ com isolamento de sujeito) combinado com **crypto-shredding ChaCha20-Poly1305 AEAD por slot + KEK off-FTL + `F_FULLFSYNC`** (para validade real em SSD/NVMe físico, respondendo ao alerta honesto do Paper 1 §5.5 e ao Corolário de maleabilidade $\mathbb{F}_2$ CRC32 $L \ge 5\text{ B}$ do Paper 0 v2), avaliado sob ataques *Membership Inference Attack* (MIA) e *Extraction Attack* contra `SISA`, *gradient ascent* e retreinamento completo.
  2. **Guarda `DualPH` + Benchmarks públicos de Detecção de Intrusão / Anomalias de Rede em RAM $\mathcal{O}(1)$:** implementar a guarda `DualPH` anti-*Boiling-Frog* (`0%` FP) e avaliar `SCache` + `Branch C` + abstenção `0x00` em datasets padrão (`UNSW-NB15`, `CIC-IDS2017`/`2018`, `CTU-13` ou `LANL Cyber`) contra `Kitsune`, `Isolation Forest` streaming e `RRCF`, medindo AUROC/F1, resistência a *adversarial poisoning/evasion* e consumo fixo de RAM sob DDoS/flooding.
  3. **Campanha de Fuzzing Massivo & Segurança de Memória:** executar `libFuzzer` / `AFL++` (`100M+` entradas mutadas por parser/container: `.sfield.scar v9`, `.uscar v2`, `SC2DSCAR v2/v3`, `SCARNDv1`, `SZR6 v2`, FITS MEF, NetCDF-3, DEFLATE) comprovando `0` crashes, `0` leaks, `0` OOB e `0` DoS algorítmico sob a álgebra `Lei 1`.
  4. **Modelo de ameaças formal ($\mathcal{T}_{\mathrm{P3}}$):** definir explicitamente fronteiras de integridade estrutural `CRC32` vs. autenticidade criptográfica AEAD contra atacante com acesso de escrita ao disco.

---

### Paper 4 — Integradores Simpléticos & Lie-Group de Longa Duração (`Fronteira A`)
- **Tese central:** A composição do fluxo simplético `Cayley–Woodbury` (`Schur 2×2` + Strang de 2 chamadas) com aritmética `2-Slice Dekker`, `BW16` e dither `Noble-8` 128-bit permite integração reversível de longa duração em sistemas `N`-corpos, dinâmica orbital e PDEs conservativas sem deriva secular de energia e com memória de ativações $\mathcal{O}(1)$.
- **Gaps obrigatórios:** Suíte de benchmarks físicos (`Kepler`/`N`-corpos, osciladores rígidos, PDEs Hamiltonianas) em `native/` comparando erro de energia/invariantes contra `Störmer–Verlet`, `RK4` e integradores implícitos Gauss–Legendre.

### Paper 5 — `SCache` Federado Comutativo & Unlearning Multi-Tenant Distribuído (`Fronteira C`)
- **Tese central:** Como os acumuladores de precisão de `SCache` são aditivos/comutativos, múltiplos nós de borda podem fundir estatísticas de precisão sem transmitir dados brutos e executar unlearning distribuído verificável usando árvores de chaves `GGM` e downdates `Woodbury` (`Paper 0.1 + Paper 3`).
- **Gaps obrigatórios:** Protótipo nativo multi-nó (`C11`) demonstrando fusão exata comutativa, custo de comunicação sublinear, isolamento multi-tenant e remoção certificada entre nós.

### Paper 6 — Co-Design Hardware `Unified-Memory` & Contêineres 4D (`Fronteira B`)
- **Tese central:** O co-design soberano de `Apple Metal bytesNoCopy` + `Indirect Command Buffers (ICB)`, `CUDA WMMA 2-Slice Dekker` e o formato `SZR6 v3` 4D PDE estabelece leis de escala medidas de banda efetiva e energia (`J/token`, `GB/s`) desacoplando capacidade de modelo do footprint ativo de memória.
- **Gaps obrigatórios:** Perfilamento de energia e banda em hardware real (Apple Silicon + NVIDIA L4/A100/H100/Blackwell) e especificação/benchmark do container `SZR6 v3` em campos 4D espaço-temporais.

### Paper 7 — Termodinâmica Bregman–Tsallis Geral & Potenciais de Landau (`Fronteira D — 4ª Fronteira Teórica`)
- **Separação estrita em 2 níveis (Zero Sobreposição com Papers 0 v2 e 2a):**
  - **Nível 1 (já alocado nos papers existentes):** o caso concreto $(\alpha = 1.5, p = 3)$ — identidade Bregman–Tsallis-1.5 com folga dual KKT $[\lambda^* - z_y]_+$, cota Top-1 `0.39052429` e hierarquia $C^{2p-1}\setminus C^{2p}$ — reside no **Paper 0 (`v2`)**, enquanto a ponte empírica `bpb_eps` e o escalonamento `PPMI-1.5` residem no **Paper 2a**.
  - **Nível 2 (contribuição primária exclusiva do Paper 7):** teoria geral $(\alpha \in (1, 2], p \ge 3)$ unificando geometria-$\alpha$ de Amari, dualidade conjugada $(q, q')$ com Hellinger `PPMI`, energia livre de Helmholtz $\mathcal{F}_\alpha$, transições de fase de suporte esparso e paisagens críticas de Landau $\psi_{\tau,p}$ (`IEEE TIT` / `JMLR`).
- **Gaps obrigatórios:** Provas fechadas para todo $\alpha \in (1, 2]$ e $p \ge 3$, diagramas de fase numéricos reprodutíveis em `C11` e análise espectral completa da dualidade conjugada.

---

## 4. Regras de Não-Sobreposição (Anti-Autoplágio) & Gate Obrigatório

1. **Matriz Estrita de Fronteiras Editoriais (10 Trilhas / 4 Fronteiras A–D — Zero Autoplágio):** Cada resultado experimental ou teorema principal aparece como contribuição primária em **um único paper**; os demais papers apenas citam o resultado publicado para contexto:

| Contribuição / Teorema / Benchmark Primário | Único Paper Primário | Regra de Citação Cruzada |
| :--- | :--- | :--- |
| $2^E$ + CLZ DAZ + RNE $1+2^{-11}$, `Gosset E8` $\mathbb{Z}_2$ `-h_0` / `E8-MultiShell` embarcado + teto 1-esparso `3.0103 dB`, $C^5\setminus C^6$ $\psi_\tau$ & $\psi_{\tau,\mathrm{hard}}'$ + impossibilidade polinomial, `Cayley` bypass `S_t>10^4` + Strang vs Lie–Trotter, `Behrens–Scharf` igualdade exata (`25.657442`) + $\lambda_m^*$, `Tsallis-1.5` caso concreto $(\alpha=1.5)$ bracket $m_{\max}$ + Newton ativo + Bregman com folga dual $[\lambda^*-z_y]_+$ + cota Top-1 `0.39052429`, $\mathbb{F}_2$ CRC32 + maleabilidade $L \ge 5\text{ B}$, `Noble-8` 128-bit Split-Modular 24-primos & fronteira $d=4^m$ $\mathbb{Z}_4$-Kerdock | **Paper 0 (`v2`)** | Base matemática citada por `0.1, 1b, 2a, 2b, 3, 4, 5, 6, 7` |
| $\Delta\text{bytes}=0$ `ScarPhysicalSCacheO1`, `Thm P0.1-1..3` (retenção Grassmanniana, híbrido `FD+SCache` com promoção coerente `B_cand`, Tikhonov por slot $\lambda_i^*$, Schur $\mathcal{O}(M^2)$, árvore $\sqrt{B}$ $E_8$, fix Metal `Dw > 4096`), `NAB`/`SMD`/`MIT-BIH` $10^7\text{--}10^8$ | **Paper 0.1** (+ Journal `v2`) | Motor de streaming citado por `2a, 3, 5, 6` |
| `SC2DSCAR v2/v3`, `SCARNDv1`, `SZR6 v2`, 25 arquivos públicos (`Paper 1`), + `POPCNT_NANMASK` 3D, `W-SVD` + SVD multi-probe `FWHT` coprimo, `Masked Block-8 LDLQ + E8-MS`, `Branch C` 2-estágios, família `Twisted-E8` (`codec_mode 3/4/5`) em compressão científica N-D (`Paper 1b`) | **Paper 1 / Paper 1b** | Codec científico & alerta FTL `§5.5` citados por `0, 2b, 3, 6` |
| IA 100% Pós-Backprop (`MoS` Dual-Cone `FWHT` + `Sinkhorn-Perm`, `Chunkwise WY` gauge contrativo + replay, `m_8` Clarke adjunto, `PointScarFlow 3D` Polar + 4-passos, `V1` escala-invariante, `PPMI-1.5` alternado, ponte empírica `L_FY -> bpb_eps`, **8º Eixo Isométrico de Resolução Cristalina `Twisted-E8` `0.0-ULP` via `0x00`**), treino `CUDA 80GB` `enwik8`/`FineWeb-Edu`/`PG-19` vs Llama/Mamba-2/RWKV | **Paper 2a** | Arquitetura soberana citada por `3, 5, 6, 7` |
| Estudo externo `Qwen4-35B-A3B` / `Qwen3-32B`: *Weyl-Broken Twisted Residual $E_8$* (`Twisted Dual/Triple-E8`), *Angular-Race Multi-Coset $E_8$* (`Race-4×Rot`), Dualidade Ortogonal $Q^\top x$ em 1 LUT `2 KiB`, `SwiGLU D_e` `0.0-ULP`, `Block-8 LDLQ`, destilação `Tsallis-1.5` sem STE + Mac M2 16 GB `Apex-Distilled` | **Paper 2b** | Estudo isolado de operadores & inferência em checkpoint externo |
| Modelo $\mathcal{T}_{\mathrm{P3}}$, `W_fast` Woodbury $(\epsilon=0,\delta=0)$ + isolamento de sujeito, ChaCha20-Poly1305 + KEK off-FTL + `F_FULLFSYNC`, guarda `DualPH` + benchmarking adversarial de `Branch C` em IDS/envenenamento, álgebra `Lei 1` + DoS, `UNSW-NB15`/`CIC-IDS2017` + `libFuzzer` `100M+` | **Paper 3** | Base de segurança e unlearning citada por `5` |
| Integradores simpléticos/Lie-group `Cayley + 2-Slice Dekker + BW16 + Noble-8` em `N`-corpos/orbital/PDE (**Fronteira A**) | **Paper 4** | Trilha independente de computação científica |
| Agregação federada comutativa de precisão `SCache` + unlearning multi-tenant distribuído & GGM key trees (**Fronteira C**) | **Paper 5** | Sistemas distribuídos/segurança sobre `0.1 + 3` |
| Co-design Metal `bytesNoCopy`/ICB + CUDA WMMA + `SZR6 v3` 4D PDE & leis de Joule/banda (**Fronteira B**) | **Paper 6** | Arquitetura de sistemas e hardware sobre `2a/2b` |
| Teoria geral $(\alpha \in (1,2], p \ge 3)$ de termodinâmica Bregman–Tsallis, geometria-$\alpha$ de Amari, dualidade conjugada $(q, q')$ com Hellinger `PPMI`, energia livre de Helmholtz $\mathcal{F}_\alpha$, transições de fase de suporte esparso e paisagens de Landau $\psi_{\tau,p}$ (**Fronteira D — 4ª Fronteira Teórica**) | **Paper 7** | Trilha teórica dedicada (`IEEE TIT`/`JMLR`), separada do caso concreto $(\alpha=1.5, p=3)$ do Paper 0 v2 |

2. **Suíte Reprodutível Própria por Paper:** Cada pasta `paperX_*/reproducibility/` segue exatamente o padrão inaugurado no Paper 1 (`Makefile`, `download_*.py` SHA-256, `bench_*_native.c`, `bench_*_competitors.py`, `generate_*_figures.py`, `requirements.txt`, `.gitignore`, zero Python dentro de `native/`).
3. **Gate Inviolável Pré-Submissão:** Nenhum paper da série avança para publicação sem **`3/3 VERDICT: CLEAN_ZERO_BUGS`** dos 3 pareceristas independentes (`Top-Venue Reproducibility Referee`, `Hostile Scientific Referee` e `Senior Editor`), conforme [scientific_publishing_gate.md](../.agents/skills/scar-native-engineering/references/scientific_publishing_gate.md).

---

## 5. Nota sobre Arquivos Legados em `paper_latex/`

Os rascunhos históricos na raiz `paper_latex/main.tex` e `paper_latex/public_data_paper/` (novembro/2026) são versões anteriores à separação da série e à consolidação soberana atual; permanecem preservados apenas para referência histórica e **não** devem ser submetidos diretamente. A trilha oficial de publicação segue as **10 trilhas independentes** estruturadas neste roadmap (`0, 0.1, 1/1b, 2a, 2b, 3, 4, 5, 6, 7`, cobrindo as 4 fronteiras teóricas/sistêmicas **A, B, C e D**).
