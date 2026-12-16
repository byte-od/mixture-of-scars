# Playbook de Rigor Científico, Reprodutibilidade & Gate Obrigatório dos 3 Pareceristas (`Paper / Benchmarks / Figuras`)

Este manual consolida as lições forenses extraídas de revisões hostis em padrão **SC / ACM TOMS / IEEE TPDS / ApJS** e torna **OBRIGATÓRIA** a auditoria independente por **3 pareceristas complementares** antes de finalizar qualquer manuscrito LaTeX, tabela de benchmark, figura científica ou pacote de artefatos (`paper_latex/`).

---

## 1. Gate Obrigatório dos 3 Pareceristas (`3/3 VERDICT: CLEAN_ZERO_BUGS`)

Nenhuma entrega de paper científico, atualização de benchmarks ou geração de figuras pode ser declarada concluída sem aprovação unânime (**`3/3 VERDICT: CLEAN_ZERO_BUGS`**) de 3 subagentes independentes (`research`):

| Papel | Foco Forense Obrigatório | Critério de Bloqueio (`REJECT` imediato se violado) |
| :--- | :--- | :--- |
| **1. `Top-Venue Reproducibility Referee`** | Reprodutibilidade *Artifact Evaluation* (SC AD/AE, ACM TOMS RCR): scripts commitados e *path-independent*, DOIs verificados, contagens exatas no `HEAD`, re-execução única a partir de 1 commit, protocolos de tempo (`warmup`, repetições, mediana + IQR), veracidade de `compute-sanitizer` e residência em L2. | Referência a diretórios privados (`scratch/`, `/Users/...`), DOI apontando para outro trabalho, asserções infladas/defasadas, mistura de binários pré/pós-commit, célula não-medida em tabela de throughput, omissão de `fin_rmse` ou de regimes onde o rival vence (ex.: `libzfp 4×16`). |
| **2. `Hostile Scientific Referee`** | Zero exageros/marketing, justiça absoluta de baselines, fidelidade código-vs-equação e integridade visual das figuras. | Linguagem promocional (`"Sovereign"`, `"1st overall"`, `"catastrophic"`, `"Phantom"`, `"Honest"`, `"!"`, códigos internos `M5.6/P4/P5`), omissão de modo do rival (`ZFP fixed-rate` vs. `fixed-accuracy`), omissão do contra-argumento de máscara externa 1-bit + `SZ3`/`SPERR`, viés circular no `SCache`, erro de hipótese/domínio em equações/proposições ou barras divergentes invertidas em figuras. |
| **3. `ACM TOMS / SC Senior Editor`** | Coesão narrativa, estrutura de publicação *top-venue*, completude de evidências e bibliografia. | Ausência de seção dedicada de `Related Work` + Matriz de Capacidades, ausência de ablação real por componente em C11, tabelas omissas para claims do Abstract (ex.: Legacy v2 ou 5/5 Raw-`NaN`), falta de fórmulas de complexidade/layout de bitstream ou ausência de Apêndice de Reprodutibilidade. |

---

## 2. Checklist Anti-Exagero & Linguagem Acadêmica (Zero Hype)

1. **Vocabulário Estritamente Acadêmico:**
   - **Proibido em papers/figuras:** `"Sovereign"`, `"Zero-Dependency"` (use `"Zero-Third-Party-Dependency"` ou `"Self-Contained"`, pois linka `libc`/`libm`/OS/GPU), slogans em `\date{}`, `"1st overall"` (qualifique métrica, canal, razão e conjunto de 4 codecs), `"catastrophic"`, `"Phantom"`, `"universal"`, `"Honest Boundaries/Trade-Off"`, `"Outdated"` (use `"Classic / Legacy Corpus"`), `"zero-overhead"` para passes de encoder (use `"bitstream-neutral (zero-byte-overhead, encoder-only)"`), pontos de exclamação `!` e jargão interno de repositório (`M5.6`, `P4`, `P5`, `scratch/`).
   - **`"Pareto frontier"`:** Jamais reivindique dominância de Pareto se algum rival domina em `(ratio, RMSE)`, `(ratio, speed)`, `(ratio, strict L_inf)` ou `4×4` seek; descreva o **ponto operacional específico** (*joint $\mathcal{O}(1)$ row-strip access + built-in bitmask isolation + lower fixed-rate distortion than ZFP rate mode*).
   - **Dimensionamento:** Nunca subtraia bytes de uma razão adimensional (`1.00x minus fixed header`); expresse o teto exato em bytes (`128 B + align_64(4RC)`).
   - **Unidades:** Use `bpp` (bits per element/float), nunca termos de LLM (`bpw`).

---

## 3. Justiça de Baselines & Divulgação Obrigatória de Ressalvas

1. **Modos do `ZFP 1.0.1`:**
   - Rotule explicitamente **`ZFP 1.0.1 (fixed-rate)`** em toda comparação iso-ratio $\mathcal{O}(1)$ e **`ZFP 1.0.1 (fixed-accuracy)`** em gráficos $L_\infty$ (como Fig. 4d).
   - Divulgue abertamente que `ZFP fixed-rate` é o único modo com acesso aleatório $\mathcal{O}(1)$, enquanto `ZFP fixed-accuracy`/`fixed-precision` sacrificam $\mathcal{O}(1)$ sem índice externo mas superam tanto `ZFP fixed-rate` quanto `ScarCodec` em RMSE e erro de pico.
2. **Contra-Argumento da Máscara Externa 1-Bit (`SZ3` / `SPERR` / `ZFP`):**
   - Reconheça explicitamente que pipelines externos podem pré-limpar `NaN`s + comprimir uma máscara 1-bit separada (`zstd`/`gzip`, custo tipicamente `< 0.01–0.05 bpp` em costas/FOVs coerentes) e reaplicá-la no pós-decode. Posicione `ZERO_MASK`/`POPCNT_NANMASK` de forma neutra como isolamento em **container único com busca $\mathcal{O}(1)$ por bloco sem *sidecar***.
3. **Random-Access Seek (`libzfp` & Sub-Chunking):**
   - Divulgue sempre os 3 padrões de `libzfp`: `4×4` (16 floats), **`4×16` (64 floats — igual contagem de elementos que `1×64`!)** e `1×64` (256 floats decodificados por amplificação de leitura `4×`).
   - Calcule razões de speedup **estritamente no mesmo tier/ratio** (ex.: VQ4 vs. `SZ3`/`SPERR` no ratio VQ4 — nunca dividir full-chunk VQ4 por seek E8!).
   - Reporte também **sub-chunking Zarr (`64×64` / `4×64`)** e caveate explicitamente o overhead de wrapper Python `imagecodecs` e a dependência do tamanho do chunk.
4. **Throughput GPU (CUDA vs. Metal vs. CPU):**
   - Qualifique **desde o Abstract** toda métrica CUDA como **device-resident kernel-only (`cudaEvent`, excluindo PCIe H2D/D2H)**, e informe explicitamente quando o working set cabe 100% na **cache L2** da GPU (ex.: `17.6 MB < 50 MB` L2 H100; `8.4 MB < 48 MB` L2 L4) — reportando também end-to-end PCIe quando disponível.
   - **Proibido** colocar `"Zero-Sync ready"` ou `"Async ready"` em tabelas intituladas *"Measured throughput"*; use `"— (unbenchmarked)"`.
   - Jamais compare na mesma linha workloads ou `k_spec` diferentes (`k_spec=8` vs. `k_spec=4` muda trabalho em `2×`!); alinhe inputs e parâmetros exatamente.
   - Reporte também o gargalo real de encode 3D (`JWST MRS` `D0=544`: $\mathcal{O}(D_0^3)$ Jacobi SVD).
5. **`SCache` $\mathcal{O}(1)$ e Condicionamento `Behrens--Scharf`:**
   - **Proibido** esconder vitórias de rivais (ex.: `FD SVD` vence `MIT-BIH 119 PVCs`: `0.9951` vs. `0.9766`) ou omitir assimetrias de avaliação: divulgue critérios de gating (evite seleção circular na EEG ou rotule-a explicitamente como filtro de eventos de alta surpresa), compare pegada de bytes/paradigma (`48` polos episódicos `2.1 KB` vs. `FD` linear posto-4 `512 B` + normalização Classe-1 no Shuttle), especifique fração de máscara (`50%` canais ímpares), e enquadre `Ring-512` apenas como *sanity check* de horizonte (jamais misture cosseno e recall no mesmo eixo Y!).
   - Em RFI/LIGO: esclareça que Nita–Gary SK é um detector temporal/espectral 1D pós-beamforming (não um competidor espacial LCMV/MVDR) e reporte o **teto de cosseno pré-compressão** do próprio projetor `Behrens--Scharf`.

---

## 4. Fidelidade Código-vs-Equação & Integridade de Figuras

1. **Verifique cada equação/proposição contra o código C11 linha a linha:**
   - **Eq. (1) Bilateral $2^E$:** `use_deadband` `[0.25, 4.0]` aplica-se **somente** no passo secundário do ramo `col-first`; `e_r + e_c ∈ [-600, 260]` exige avaliação em `FP64` (ou `uint64` no Metal) com clamp em `[-FLT_MAX, +FLT_MAX]`; apenas o shift $2^E$ é exato na mantissa (divisão por $m \in [1, 2)$ arredonda normalmente).
   - **Prop. 1 (Máscaras):** Exige hipótese explícita **`preserve_exact_zeros != 0`** (padrão); inclui identidade bit-a-bit $\operatorname{bits}(\hat{X}_{ij}) = \operatorname{bits}(X_{ij})$ para `-0.0f`; distingue `SC2DSCAR v2` (bitplanes esparsos `POPCNT`) de `SC2DSCAR v3` (planos densos por bloco); especifica política Top-$K$ para `NaN`s não-canônicos e $\pm\infty$.
   - **Lattice / 3D / Zarr:** `D_4` VQ4 usa **249 codewords simétricos** em LUT de 256 entradas (7 slots livres); `SCARNDv1` é decomposição **mode-0 spectral SVD (1-mode Tucker)**; `SZR6 v2` garante `0-ULP` na **conversão de dtype/endianness**.
   - **Eq. (3) `Behrens--Scharf` & `Branch C`:** Após poda $\sin\theta_m < \sin\theta_{\min}$ e rotação $U_J = U_{\mathrm{cand}} V_{\mathrm{kept}}$, $\mathcal{R}(U_S)\cap\mathcal{R}(U_J)=\{0\}$; o limite $1/\sin^2\theta_{\min}$ é de **ganho de potência (variância)** de ruído térmico; o gate MP é uma **heurística finita motivada pela borda de Marchenko–Pastur** usando a mediana $\lambda_{\mathrm{med}}$ e fator $4\times$; em `Branch C`, $\|P_{\mathrm{Branch\,C}}\|_2 = 1.00$ limita o **vazamento no subespaço alvo** a $\le 1.00\times$.
2. **Regras de Ouro para Figuras (`generate_paper1_figures.py`):**
   - **100% Data-Driven:** Ler todos os números diretamente de TSVs/binários gerados pelo harness commitado — **zero arrays hardcoded** divergindo do texto.
   - **Barras Divergentes em Escala Log:** Valores `< 1.0` DEVEM divergir para a **esquerda a partir de `x = 1.0`** (`left = val, width = 1.0 - val`), nunca da borda esquerda para a direita!
   - **Sem Mistura de Regimes no Mesmo Painel:** Não rotule mapas de erro zero-filled (`8.50×`, `9.89×`) com `100% NaNs` de execuções raw-`NaN` (`15.36×`, `12.29×`); mantenha janelas LIGO idênticas entre painéis e imprima o cosseno de ambos os codecs na legenda; jamais misture unidades diferentes (`cosine` vs. `recall fraction`) no mesmo eixo Y.

---

## 5. Higiene de Reprodutibilidade & Metadados

1. **Zero Caminhos Privados / Zero Mistura de Commits:** Todo driver de benchmark, gerador de figuras e `requirements.txt` usado no paper DEVE residir em diretório versionado e *path-independent* (ex.: `paper_latex/<paper>/reproducibility/`, estritamente **fora** de `native/` para preservar `AGENTS.md §1`). Todos os números do manuscrito devem vir de uma única execução limpa no commit `HEAD`.
2. **Protocolo de Tempo Explícito:** Documente sempre número de *warmups* (`>= 2`), repetições cronometradas (`>= 5`–`9`), estatística central (**mediana**) e dispersão (**IQR** ou intervalo min–max); jamais destaque pico isolado (`pk`) sem protocolo.
3. **Verificação Forense de Metadados:** Confirme via API/headers que DOIs Zenodo apontam exatamente para o artefato do paper (nunca reutilize DOI de preprint anterior), que o intervalo de anos do corpus reflete todos os datasets reais (ex.: `1992–2026` com Shuttle 1992/1994 e ROSAT 1999), que todas as bases públicas têm citação BibTeX, que asserções de teste refletem a contagem exata do `HEAD` (`static sites` + `runtime checks`), e que `compute-sanitizer` cita estritamente os binários/ferramentas efetivamente executados em hardware real.
