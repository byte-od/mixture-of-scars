# Estudo Ponta a Ponta do Fluxo de Aprendizado Ativo Desde `T = 0` (`mixture-of-scars` / `ScarField v11.2-Harmonic`)

Este documento foi construído diretamente a partir do código-fonte real executável do repositório `/Users/juliocesarreisfilho/Projects/scar-cache` (pacotes `scar_field/`, `scar_cache/`, `scar_codec/` e scripts de treinamento `scripts/colab_train_4h_heavy_v11_2.py`, `scripts/colab_train_scar_field_v11_harmonic_tabula_rasa.py`, `scripts/export_and_eval_local_scarfield.py` e `scripts/run_m_bench_r4_learning_3d_mps.py`), sem depender de comentários, docstrings ou resumos externos.

O objetivo é servir como material de estudo pessoal em português claro e acessível, rastreando **cada etapa individual** pela qual os bytes passam desde a inicialização em `T = 0` até as atualizações finais de cristais, cicatrizes, memória constante $\mathcal{O}(1)$, marcha elástica, consolidação e exportação em disco.

---

## Sumário

1. [Glossário Base em Linguagem Leiga](#1-glossário-base-em-linguagem-leiga)
2. [Diagramas de Fluxo Ponta a Ponta (Mermaid)](#2-diagramas-de-fluxo-ponta-a-ponta-mermaid)
   - [2.1 Visão Macro Ponta a Ponta (`T = 0` até Exportação)](#21-visão-macro-ponta-a-ponta-t--0-até-exportação)
   - [2.2 Subfluxo do Barramento `SCache` $\mathcal{O}(1)$ em 5 Camadas](#22-subfluxo-do-barramento-scache-mathcalo1-em-5-camadas)
   - [2.3 Subfluxo do Adjunto Reversível $\mathcal{O}(1)$ e Atualização `E8 + Vernier`](#23-subfluxo-do-adjunto-reversível-mathcalo1-e-atualização-e8--vernier)
3. [Fluxo Completo Etapa por Etapa Desde `T = 0`](#3-fluxo-completo-etapa-por-etapa-desde-t--0)
   - [Fase 0 — Preparação Estrutural em `T = 0` (Antes do 1º Byte)](#fase-0--preparação-estrutural-em-t--0-antes-do-1º-byte)
   - [Fase 1 — Entrada dos Bytes e Percepção Sem Tokenizador](#fase-1--entrada-dos-bytes-e-percepção-sem-tokenizador)
   - [Fase 2 — Tempo Próprio Relativístico e Barramento `SCache` $\mathcal{O}(1)$](#fase-2--tempo-próprio-relativístico-e-barramento-scache-mathcalo1)
   - [Fase 3 — Macro-Ciclos Adaptativos `S1 / S2 / Gate G0` e Roteamento `MoS`](#fase-3--macro-ciclos-adaptativos-s1--s2--gate-g0-e-roteamento-mos)
   - [Fase 4 — Decisão na Cabeça Esférica e Cálculo Analítico das Discrepâncias](#fase-4--decisão-na-cabeça-esférica-e-cálculo-analítico-das-discrepâncias)
   - [Fase 5 — Reversão Analítica $\mathcal{O}(1)$ e Atualização de Cristais, Vernier e Polos](#fase-5--reversão-analítica-mathcalo1-e-atualização-de-cristais-vernier-e-polos)
   - [Fase 6 — Consolidação Contínua, Calibração, Sono `.uscar`, Marcha Elástica, Recozimento e Exportação](#fase-6--consolidação-contínua-calibração-sono-uscar-marcha-elástica-recozimento-e-exportação)
   - [Nota Técnica: Wrappers Multi-Trabalhador e Ramos de Fallback](#nota-técnica-wrappers-multi-trabalhador-e-ramos-de-fallback)
4. [Caminhada Concreta Passo a Passo com Bytes Reais (Medida em Execução Real)](#4-caminhada-concreta-passo-a-passo-com-bytes-reais-medida-em-execução-real)
   - [4.1 Estado Concreto Inicial em `T = 0` (Antes da Entrada do 1º Byte)](#41-estado-concreto-inicial-em-t--0-antes-da-entrada-do-1º-byte)
   - [4.2 Tabela Completa de Transformação Byte a Byte (`t = 0..26`, sem omissões)](#42-tabela-completa-de-transformação-byte-a-byte-t--026-sem-omissões)
   - [4.3 Medições Reais de Invariância $\mathcal{O}(1)$, Discrepância, Marcha Elástica, Atualização e Exportação](#43-medições-reais-de-invariância-mathcalo1-discrepância-marcha-elástica-atualização-e-exportação)

---

## 1. Glossário Base em Linguagem Leiga

Antes de acompanhar a jornada de cada byte, vale fixar em termos simples os conceitos geométricos, numéricos e matriciais usados diretamente no código deste repositório:

- **Vetor, norma e esfera unitária ($S^{D-1}$):** Um vetor de dimensão $D$ é uma lista ordenada de $D$ números (por exemplo, $D = 64$ ou $D = 512$). O comprimento desse vetor — chamado de **norma euclidiana** ($\|x\|_2$) — é a raiz quadrada da soma dos quadrados de suas coordenadas. Quando dividimos todas as coordenadas pelo próprio comprimento ($\hat{x} = x / \|x\|_2$), o vetor passa a ter comprimento exato igual a `1.0`. O conjunto de todos os vetores com comprimento `1.0` em $D$ dimensões forma a casca de uma **esfera unitária** $S^{D-1}$. Nela, números não explodem para o infinito nem encolhem até zero: tudo o que importa é a **direção** apontada na esfera.
- **Produto interno e cosseno ($\langle a, b \rangle$):** Quando dois vetores unitários $a$ e $b$ estão na esfera, multiplicar coordenada a coordenada e somar ($\sum_i a_i b_i$) resulta exatamente no **cosseno do ângulo** entre eles: `+1.0` se apontam exatamente na mesma direção, `0.0` se são perpendiculares (independentes, sem mistura) e `-1.0` se apontam para lados opostos (antípodas).
- **Ortogonalidade e espaço tangente ($T_w S^{D-1}$):** Dois vetores ou subespaços são **ortogonais** quando formam ângulo reto ($90^\circ$, produto interno igual a `0`). Quando um vetor $w$ mora na superfície da esfera, não podemos simplesmente somar uma correção qualquer $g$ nele sem sair da esfera; primeiro removemos a parte que aponta para fora ou para dentro da esfera ($g_\perp = g - \langle g, w \rangle w$). Esse vetor $g_\perp$, perpendicular a $w$, mora no **plano tangente** $T_w S^{D-1}$ — a direção exata para "caminhar sobre a casca da esfera".
- **Retração exponencial (geodésica):** Depois de achar a direção tangente unitária $u$ na esfera, andar um passo $\theta$ sobre o círculo máximo da esfera significa girar o ponto atual usando seno e cosseno: $w_{\text{novo}} = \cos(\theta)\,w + \sin(\theta)\,u$. O comprimento continua exato em `1.0`.
- **Divisão por potências exatas de 2 (Sterbenz–Dekker $2^E$):** Números `float32` no computador guardam um sinal, uma mantissa (os dígitos significativos) e um expoente de base 2 ($2^E$). Quando um valor é gigantesco (ex.: `1e20`) ou minúsculo (subnormal `< 1.18e-38`), somas e multiplicações comuns estouram ou zeram. O código inspeciona os bits do expoente IEEE-754 (`(bits >> 23) & 0xFF`) e multiplica ou divide por potências exatas de 2 ($2^{-E}$ antes da conta, $2^{+E}$ depois). Multiplicar por $2^E$ muda apenas o expoente binário sem alterar nenhum dígito da mantissa (`0 ULP` de erro).
- **Subespaços Bipartidos (`S_form` $\perp$ `S_world`):** Em vez de misturar tudo em um único vetor, o sistema mantém duas esferas separadas: a esfera de **forma (`S_form`)**, responsável pela grafia local, sequência imediata e sintaxe dos bytes, e a esfera de **mundo (`S_world`)**, responsável pelo significado conceitual independente da grafia superficial.
- **Fita de gravação de derivadas (*tape*):** Nos sistemas convencionais de diferenciação automática, o programa grava na memória uma fita gigante contendo cada tensor intermediário calculado na ida para conseguir derivar na volta. Neste repositório, **não existe fita**: `requires_grad_(False)` está ativo em 100% dos parâmetros e todo cálculo reverso usa equações algébricas exatas fechadas sob `@torch.no_grad()`.
- **Estimador direto (*Straight-Through Estimator*, `STE`):** Atalho comum em quantização discreta onde, na ida, arredonda-se um número para um degrau discreto (`{-1, 0, +1}`), mas na volta finge-se que a derivada do degrau é `1` (como se o arredondamento não existisse). Este repositório **proíbe o `STE`**: usa uma curva suave racional $C^1$ cuja derivada tangente real $\psi'(z)$ existe de verdade na esfera.
- **Cristal `Gosset E_8`, célula de Voronoi, Vernier e *nibble* de 4 bits:** O cristal `E_8` é um conjunto fixo de 256 pontos de referência em 8 dimensões (1 ponto para cada valor de um byte `0..255`). A **célula de Voronoi** de um código do cristal é a região ao redor dele que contém todos os vetores 8D mais próximos desse código do que de qualquer outro. Como um salto discreto entre células é grande demais para ajustes finos, o sistema usa um **Vernier** — nome inspirado na régua secundária de precisão de um paquímetro mecânico — para guardar o pequeno deslocamento fino dentro da célula atual como número inteiro. No modo de 4 bits, cada número inteiro (`-8..+7`) cabe em um ***nibble* (meio byte de 4 bits)**, permitindo guardar dois valores por byte `uint8`.
- **Posto baixo, posto completo e matriz antissimétrica:** Uma matriz grande $[O, I]$ tem **posto completo** quando suas direções são livres por toda a tabela. Quando ela é escrita como produto de duas matrizes finas $[O, r] \times [r, I]$ com $r$ pequeno, dizemos que tem **posto baixo** $r$ (captura apenas $r$ eixos principais com muito menos memória). Uma matriz é **antissimétrica** quando satisfaz $\Omega^T = -\Omega$ (sua transposta é o negativo dela mesma, com zeros na diagonal); na geometria, matrizes antissimétricas geram rotações puras que nunca esticam nem encolhem vetores.
- **Transformação simplética e álgebra de Lie:** Na física e na geometria, uma transformação **simplética** preserva áreas e volumes de pares acoplados; aqui, a transformação de Cayley gira vetores na esfera mantendo norma exata `1.0` e permitindo desfazer o giro com sinal invertido (`-dt`). As matrizes que geram esses giros tangentes formam a **álgebra de Lie** das rotações.
- **Identidade de Woodbury, matriz de Gram SPD e iteração cúbica de Halley:** A **identidade de Woodbury** é um atalho algébrico exato que troca a inversão de uma matriz gigante $D \times D$ modificada por posto $2r$ pela inversão de uma matriz minúscula $2r \times 2r$. Uma **matriz de Gram SPD** ($K K^T + \lambda I$) mede todos os produtos internos entre chaves e é **Simétrica Definida Positiva (`SPD`)**, ou seja, estritamente positiva e sempre invertível. A **iteração cúbica de Halley** calcula $A^{-1}$ na GPU/MPS usando apenas multiplicações de matrizes ($X_{k+1} = X_k(3I - 3AX_k + (AX_k)^2)$), triplicando os dígitos corretos a cada passo sem precisar enviar a matriz para a CPU.
- **Projetor oblíquo vs. projeção ortogonal:** Uma projeção **ortogonal** derruba um vetor perpendicularmente ($90^\circ$) sobre um plano. Um **projetor oblíquo** (Behrens–Scharf) derruba o vetor ao longo de uma direção inclinada escolhida sob medida para apagar uma interferência correlacionada (`jammer`) mesmo quando ela não faz $90^\circ$ com o sinal útil, preservando intacto o sinal desejado.
- **Subespaço nulo e traço médio:** O **subespaço nulo** de tarefas antigas é o conjunto de direções que não altera o comportamento já aprendido antes (`G_past * direcao = 0`), funcionando como um espaço livre para aprender coisas novas sem apagar as antigas. O **traço médio** de um bloco quadrado `64x64` é a média da sua diagonal principal, medindo a energia média por canal naquele bloco.
- **Sela e sonda de sela:** Uma **sela** é um ponto de equilíbrio plano onde a derivada atual dá zero (por exemplo, quando um multiplicador de escala `tau_base = 0` e `gamma_scar = 0` bloqueia a passagem do sinal de erro). A **sonda de sela** testa temporariamente `tau = 1.0` apenas para descobrir para que lado sair desse bloqueio.
- **Recuo analítico do erro (*pullback*), recozimento (*annealing*) e desvio numérico (*drift*):** O **recuo analítico** traduz a discrepância da saída de uma camada na discrepância equivalente em sua entrada e em seus parâmetros por fórmula exata. O **recozimento progressivo** reduz gradualmente os acumuladores auxiliares (Vernier e cicatriz rápida) até zero, travando 100% dos pesos no cristal puro `E_8 + 2-bit`. Isso elimina qualquer **desvio numérico** (diferença entre o que o modelo faz durante o treinamento e o que faz após exportado em disco).

---

## 2. Diagramas de Fluxo Ponta a Ponta (Mermaid)

### 2.1 Visão Macro Ponta a Ponta (`T = 0` até Exportação)

```mermaid
flowchart TD
    T0["T = 0: ScarFieldConfig + Cristal Gosset E8 [256,8] + Quadros Fresnel/GF(8) MUB<br/>requires_grad_(False) em 100% dos parâmetros"]
    T0_SPEC["Semeadura Tabula-Rasa (spectral_init_v10.py)<br/>PPMI-1.5 algébrico + SVD -> S_form perp S_world"]
    T0_CRIST["Cristalização Zero-Sombra (UnifiedVoronoiVernierE8Updater)<br/>Deleta weight_sphere FP32 -> E8 1.000 bpw + Cicatriz 2-bit + Vernier INT4/8"]
    T0 --> T0_SPEC --> T0_CRIST

    IN["Entrada Bruta UTF-8: [B_cand, T] uint8/int64 (preenchida com 0x20)<br/>Controles: 0x02 (STX), 0x03 (ETX), 0x04 (EOT), 0x00 (Vácuo OOC)"]
    SCOUT["Batedores de Fronteira S1 (System1CorpusScoutFleet, record_curriculum=False)<br/>Pontua surpresa + incerteza do Juiz -> filtra janelas degeneradas -> seleciona [B, T]"]
    T0_CRIST --> IN --> SCOUT

    FE1["ByteShockFrontEnd: Clamp [0..255] + Normalização na Esfera (2^E)"]
    FE2["Superposição Causal Multi-Escala (lags 1,2,3,5,8,13) + Fase de Repetição (5,13,21)"]
    FE3["Morfema Delimitado + Reflexo Tsallis-1.5 -> Surpresa s_t + Fechamento FIR"]
    FE4["Coalescência Causal F2 (limiar 0.32, max 6 bytes) -> Pulsos (hf_raw, hw_raw)"]
    FP["flow_percept: 2 passos Cayley-Woodbury (posto 2r) -> (hf0, hw0)"]
    SCOUT --> FE1 --> FE2 --> FE3 --> FE4 --> FP

    BUS["Barramento SCache O(1) (ChannelSelectiveKalmanScarBus)<br/>Tempo Próprio SO(2) + 5 Camadas (WY, Roda Dupla, Anel, .uscar, Tri-Compass) -> (hf_phased, bus_ctx)"]
    FP --> BUS

    GATE["Escalonamento Pós-Bus S1->S2 (margem p1-p2 < 0.22) + Máscaras Gate G0 (< 0.18)"]
    CYC["Macro-Ciclos 0..M-1: ReversibleSymplecticCayleyFlow + ReversibleBlockCayleyHarmonicMixer<br/>(+ extra_buses se M > 1). bus_hops guarda [B,T,d_bus] do bus + máscaras + prop_m (0 cópias [B,T,D] de hf/hw)"]
    MOS["MoSGeodesicDomainBank (se montado): Top-K especialistas por cosseno C^1"]
    BUS --> GATE --> CYC --> MOS

    HEAD["SphericalCapSimplexHead: De-jam + Equalização Bus + Suporte 0x00 + Tsallis-1.5 + Juiz V(hw)"]
    DISC["Discrepâncias Analíticas @torch.no_grad(): Fenchel-Young + Ghost-Jump + Juiz + Cross-Lingual +<br/>Vácuo 0x00 + In-Cone + Anti-Loop + P1 Pull-Push -> Fusão Livre de Conflitos"]
    MOS --> HEAD --> DISC

    ADJ_MOS["Reversão MoS + Recuo C^1 Racional (Zero STE) + Retração Exponencial"]
    ADJ_CYC["Reversão Macro-Ciclos M-1..0: Mixer -> Flow (Halley Cayley -dt) -> Sonda/Pesos -> extra_buses"]
    ADJ_BUS["Crédito O(1) ao Barramento: Tri-Compass + Reverse Chunkwise WY (sqrt ckpts) + Roda Dupla + Anel/qkv_e8"]
    ADJ_FE["Reversão flow_percept + Sensor Reflexo + Polos byte_form / byte_world + ngram_weights"]
    DISC --> ADJ_MOS --> ADJ_CYC --> ADJ_BUS --> ADJ_FE

    UPD["Atualização UVV (Cov Block-64 + Halley + Nulo V1 + Momento Nesterov + Newton-Schulz +<br/>Retração + fast_scar bp@ap + Noble-8 + E8/ATLS) + Polos 2D + PointScarFlow3D"]
    CONS["Consolidação V1 -> GoldenSlice -> Behrens-Scharf -> Sono .uscar (RRR) -><br/>Marcha Elástica UVV(8,16) -> Recozimento crystal_only -> Exportação .sfield.scar (CRC32 + mmap)"]
    ADJ_FE --> UPD --> CONS
```

### 2.2 Subfluxo do Barramento `SCache` $\mathcal{O}(1)$ em 5 Camadas

```mermaid
flowchart LR
    INP["Entrada no Barramento<br/>(hf0, hw0, surprise, v_sym, ids)"]

    PT["Relógio de Tempo Próprio<br/>ds = 0.02 + 0.98*s<br/>prop_t = cumsum(ds)<br/>Rotação SO(2) em pares -> hf_phased"]
    QKV["Extração Pré-Fase (hf0 sem rotação!)<br/>qkv_e8(unit(hf0, hw0)) -> q, k_ctx, v_unit, beta<br/>Ligação Causal 1-Salto: (k_ctx[t-1], v[t], beta[t])"]

    INP --> PT
    INP --> QKV

    TA["Tier A: W_fast [B,G,d_sub,d_key]<br/>Chunkwise WY paralelo (I + beta*tril(K K^T))<br/>Delta bytes = 0"]
    TB1["Tier B1: Roda Dupla Biortogonal [B,M,D]<br/>Hash em buckets + Behrens-Scharf +<br/>Inversa SPD Halley + Cap C^1"]
    TB2["Tier B2: Anel Sensorial [B,ring_len,D]<br/>Fases key_inv_freq + Cap C^1<br/>Janela deslizante de tamanho fixo"]
    TC["Tier C: Cartuchos .uscar<br/>Polos duais via Halley +<br/>Projeção A_c^T B_c^T (0 em 0x00/vazio)"]
    TD["Tier D: Tri-Compass + GoldenSlice<br/>Delta_local, P_perp_lang(Delta_origin),<br/>P_perp_lang(Delta_goal) -> tri_compass_e8"]

    QKV --> TA
    QKV --> TB1
    QKV --> TB2
    PT --> TB2
    INP --> TC
    INP --> TD
    TA & TB1 & TB2 & TC --> TD

    FUSE["Soma Ponderada por tier_mix<br/>Saturação com Preservação Exata de Zero:<br/>bus_ctx = raw_bus * rsqrt(1 + ||raw_bus||^2)<br/>(0.0 exato no vácuo)"]
    TA & TB1 & TB2 & TC & TD --> FUSE
```

### 2.3 Subfluxo do Adjunto Reversível $\mathcal{O}(1)$ e Atualização `E8 + Vernier`

```mermaid
flowchart TD
    TOP["Estado Final (hf_top, hw_top) e Discrepâncias Tangentes (ghf, ghw, gbus)"]
    REV_MIX["Reversão ReversibleBlockCayleyHarmonicMixer<br/>H_64^T BlockCayley(-dt) H_64 -> (hf_flow_out, hw_flow_out) + (dy_f, dy_w)"]
    REV_FLOW["Reversão ReversibleSymplecticCayleyFlow (k = K-1..0)<br/>Conjugação M_rev = I - (dt/2) Q^T P (Halley 10 passos)<br/>Resolve x_prev e grad_x em 1 tacada [N, 2r, 2]"]
    UPD_CYC["Só DEPOIS da reversão: Sonda de Sela (se tau=gamma=0) +<br/>atualiza gen_f_e8, gen_w_e8, scar_poles/u/v"]
    TOP --> REV_MIX --> REV_FLOW --> UPD_CYC

    WY_ADJ["Reverse Chunkwise WY Adjoint em 2 níveis (sqrt(n_chunks) ckpts <= 12 MB)<br/>Resolve sistema triangular reverso -> (dq, dk, dv, d_beta) -> dy_qkv"]
    UPD_BUS["Roda Dupla (bpre_joint) -> Anel/.uscar -> Atualiza tri_compass_e8, qkv_e8, tier_mix, ring_kappa"]
    UPD_CYC --> WY_ADJ --> UPD_BUS

    COV["Covariância Block-64 (2^E) -> Inversa Halley 8 passos (prec_mats)<br/>+ Proteção Nula V1 eps*(eps*I + G_past)^(-1)"]
    MOM["Reconstrução on-the-fly w_u (E8 + Vernier + Cicatriz Ternária + bp_f16@ap_f16)<br/>Gradiente tangente + Momento Nesterov INT4/INT8 + Newton-Schulz 5 passos + Retração"]
    FAST["Se fast_scar_rank > 0: projeta delta em b_probe -> SVD top-r (bp_f16, ap_f16) + sobra p/ Vernier<br/>Rotação FWHT-64 + Dither Determinístico Noble-8 Kronecker QMC"]
    COM["Re-codificação Gosset E8 (1.000 bpw) + Recentralização Vernier<br/>+ Atualiza tau_base/gamma_scar + A cada heal_every passos: SVD + ATLS (2-bit)"]
    UPD_BUS --> COV --> MOM --> FAST --> COM
```

---

## 3. Fluxo Completo Etapa por Etapa Desde `T = 0`

Para manter fidelidade absoluta ao código executável, cada etapa abaixo descreve **exatamente uma única transformação ou componente individual** da arquitetura ativa **`ScarField v11.2-Harmonic`** (`ScarFieldEngine` + `initialize_tabula_rasa_v10_spectral_` + `ScarFieldHarmonicNativeTrainer.step_batch_`), organizada sempre em três partes explícitas:
1. **Processo aplicado**
2. **O que muda nos dados / bytes**
3. **Por que esta etapa é necessária**

---

### Fase 0 — Preparação Estrutural em `T = 0` (Antes do 1º Byte)

#### Etapa 0.1 — Definição da Geometria e Hiperparâmetros (`ScarFieldConfig`)
- **Processo aplicado:** A função `make_colab_heavy_config` (`scripts/colab_train_4h_heavy_v11_2.py:100-168`) ou o construtor `ScarFieldConfig` (`scar_field/engine.py:186-271`) instancia o objeto de configuração antes de alocar qualquer tensor. Entre os parâmetros ativos estão: `vocab_size=256`, `d_form`, `d_world`, `d_bus`, `d_key` (ex.: `384/512/384/128` em treino pesado ou `64/64/64/64` no perfil compacto), `num_macro_cycles`, `base_rank=4`, `num_scars`, `num_subspaces`, `ring_len`, `wy_chunk_size`, `wave_lags=(1,2,3,5,8,13)`, `biorth_slots`, `biorth_buckets`, `scout_g0_theta=0.18`, `s1_steps=1`, `s2_steps=2`, `s2_surprise_theta=0.45`, `f2_coalesce_theta=0.32`, `f2_max_patch_bytes=6`, `f2_pulse_mix=0.35`, `vacuum_kappa=0.18`, `vac_bus_arbitration="world_gated"`, `plasticity_vernier_bits=4` e `plasticity_forward_mode="subvoronoi_vernier"`.
- **O que muda nos dados / bytes:** Nenhum byte de texto foi lido ainda; são fixados os tamanhos de bloco e divisores estruturais que moldarão todos os tensores na memória (todos os vetores de entrada de operadores `E8` precisam ser múltiplos de `64`, e `d_bus` precisa ser múltiplo de `num_subspaces`).
- **Por que esta etapa é necessária:** Os operadores lineares do repositório empacotam pesos de 8 em 8 dimensões no cristal `Gosset E_8` e aplicam a Transformada Rápida de Walsh–Hadamard em blocos de 64 (`FWHT-64`, `e8_lattice.py:1222-1223`). Além disso, o barramento particiona `d_bus` em `G` subespaços independentes (`proper_time_bus.py:1829`) e a memória biortogonal divide `biorth_slots` igualmente entre `biorth_buckets` (`proper_time_bus.py:1858`). Sem essas divisibilidades travadas na origem, os kernels não executariam.

#### Etapa 0.2 — Construção do Cristal `Gosset E_8` e dos Quadros Harmônicos Unitários (`build_canonical_e8_lut256` & `build_harmonic_unit_frame`)
- **Processo aplicado:**
  - `build_canonical_e8_lut256` (`scar_field/e8_lattice.py:100-131`) monta em `float32` a tabela fixa `[256, 8]` do **cristal `Gosset E_8`**. Em linguagem leiga, o `E_8` é o arranjo mais compacto e simétrico conhecido para empacotar esferas em 8 dimensões (provado ótimo por Maryna Viazovska). Como 1 byte vai de `0` a `255` (256 códigos possíveis), cada grupo de 8 números reais pode ser representado por apenas **1 byte de índice (`1.000 bpw`, bit por peso)** nessa tabela de 256 pontos:
    - Índice `0`: vetor `(0, 0, 0, 0, 0, 0, 0, 0)` — o **vácuo físico** (`0x00`);
    - Índices `1..112`: as 112 raízes do reticulado $D_8$, com dois `±2` e seis `0` (`||u||^2 = 8`);
    - Índices `113..240`: os 128 vetores espinores `(±1)^8` com número par de sinais negativos (`||u||^2 = 8`);
    - Índices `241..255`: os 15 vetores da casca externa de Hadamard $H_8$ (`h_rows = cat(h8[:1], stack((h8[1:], -h8[1:]), dim=1).reshape(14, 8))`), compostos por `h8[0]` mais **7 pares antípodas (`±h8[1..7]`)** — já que em 8 dimensões existem no máximo 8 direções mutuamente ortogonais, cada par `+h8[k]` e `-h8[k]` aponta em sentidos opostos com cosseno `-1.0` —, todos escalados para `||u||^2 = 18`.
  - `build_harmonic_unit_frame` (`scar_field/e8_lattice.py:514-604`) constrói matrizes iniciais `[rows, cols]` **100% determinísticas sem nenhuma função Gaussiana** (`0` chamadas a `randn` ou `normal_`):
    - Quando `rows <= cols`, gera **ondas Fresnel chirp** determinísticas ($\cos(\text{ang}+\phi) + \sin(\text{ang}-\phi)$ com razão áurea $\varphi = (1+\sqrt{5})/2$ — ondas cuja frequência acelera progressivamente de coordenada em coordenada, como um som que sobe de tom, garantindo que cada linha aponte para uma direção distinta) e ortogonaliza por **fatoração `QR`** (`_mps_safe_qr` na GPU ou `linalg.qr` na CPU — processo que extrai uma base perfeitamente perpendicular de ângulos retos `Q` a partir de vetores inclinados);
    - Quando `rows > cols` e `cols % 64 == 0`, usa **quadros `GF(8)` Bent/Kerdock MUB** (`[9, 64, 64]`). Em linguagem leiga, `GF(8)` é um corpo finito de 8 símbolos (aritmética exata de 3 bits) que permite construir **Bases Mutuamente Não-Enviesadas (`MUB`)**: 9 bases ortogonais diferentes onde qualquer vetor de uma base tem projeção mínima e uniforme em todas as direções das outras 8 bases, atingindo o limite teórico mínimo de interferência entre vetores empacotados na esfera (limite de Welch: cosseno máximo fora da diagonal igual a `0.125` em 64D), rotacionadas por uma matriz chirp `r_seed`.
- **O que muda nos dados / bytes:** Cria-se na memória a tabela fixa `lut_e8` de formato `[256, 8]` (`float32`) e matrizes de pesos/polos iniciais `[rows, cols]` onde toda linha tem norma exata `1.0` na esfera unitária.
- **Por que esta etapa é necessária:** Inicializações aleatórias Gaussianas sofrem concentração de norma em altas dimensões ou colapso de alinhamento no passo `T = 0`. Quadros de Fresnel e bases `GF(8)` MUB garantem que, desde o instante zero, vetores distintos estejam bem separados na esfera e o produto interno comece estritamente limitado em `[-1, +1]`.

#### Etapa 0.3 — Alocação do Grafo `ScarFieldEngine` e Desativação de Autograd (`requires_grad_(False)`)
- **Processo aplicado:** `ScarFieldEngine.__init__` (`scar_field/engine.py:291-486`) instancia todos os módulos do modelo:
  1. `frontend` (`ByteShockFrontEnd`): parâmetros `byte_form_poles [256, d_form]`, `byte_world_poles [256, d_world]`, `reflex_cap_poles [256, d_form]`, `ngram_weights` e `reflex_temp = 8.0`.
  2. `flow_percept` (`ReversibleSymplecticCayleyFlow`): dois geradores **simpléticos** (`gen_form` e `gen_world`, classe `HorizonCulledSymplecticGenerator`, cada um com `base_e8`, `scar_poles`, `scar_kappa`, `scar_u`, `scar_v` e `scar_strength` — "simplético" significa que eles preservam pares acoplados na esfera e permitem inversão exata).
  3. `bus` (`ChannelSelectiveKalmanScarBus`): `qkv_e8`, `tri_compass_e8`, frequências harmônicas `inv_freq` e `key_inv_freq`, `golden_u_lang`, `biorth_jammer_basis`, `ring_kappa = 0.35`, `tier_mix = [1.35, 0.45, 1.0, 0.30]`, `biorth_gain = 1.10`, `biorth_kappa = 0.50` e `uscar_store` (`UniversalScarCartridgeStore`).
  4. `flow`, `extra_flows`, `extra_buses`, `extra_bus_hop_gates` e `cycle_mixers` (`ReversibleBlockCayleyHarmonicMixer` com `gen_w_e8`, `gen_f_e8`, **sinais `±1` de Rademacher** `signs_w/f` — sequências determinísticas de inversão de sinal `+1`/`-1` — e `cap_kappa_w/f = 0.02`).
  5. `head` (`SphericalCapSimplexHead`): `out_form_anchors`, `out_world_anchors`, `out_bus_anchors`, `mix_weights = [0.38, 0.38, 0.95]`, `temp_scale = 6.0`, `cap_adapt_gain = 0.35`, `value_pole` e `world_jammer_basis`.
  6. Opcional `point_flow_3d` (`ScarFieldPointFlow3D`).
  Em seguida, chama `apply_harmonic_zero_gaussian_init_(self)` (`harmonic_native_learning.py:128-194`), cura cicatrizes residuais via `heal_residual_scars_svd()`, executa `p.requires_grad_(False)` em **100% dos parâmetros** e valida `assert_zero_legacy_modules()`.
- **O que muda nos dados / bytes:** Todos os módulos e parâmetros passam a residir na GPU/MPS/CPU com `requires_grad = False` (nenhuma fita de gravação de derivadas — *tape* — será gravada durante o funcionamento).
- **Por que esta etapa é necessária:** O sistema opera integralmente sem fita de diferenciação automática (`@torch.no_grad()`): desativar `requires_grad` impede qualquer alocação oculta de fita de ativações e força toda propagação reversa a usar equações algébricas exatas fechadas e memória $\mathcal{O}(1)$.

#### Etapa 0.4 — Semeadura Espectral Tabula-Rasa (`initialize_tabula_rasa_v10_spectral_`)
- **Processo aplicado:** Em `scar_field/spectral_init_v10.py:26-178`, antes do primeiro passo de aprendizado, o método lê amostras brutas de bytes UTF-8 (`sample_byte_chunks`) e calcula duas matrizes `[256, 256]` de coocorrência (`compute_bipartite_ppmi_frames`):
  1. `c_form`: transições direcionadas de curtíssimo prazo (`lag=1` peso `1.0`, `lag=2` peso `0.45`).
  2. `c_world`: coocorrências simétricas de médio prazo (`lags=(3,5,8,12)` com pesos `(1.0, 0.85, 0.70, 0.55)`).
  Para ambas, aplica a fórmula do **PPMI-1.5 algébrico de Tsallis** (`_directed_ppmi_matrix`, **zero `log()`**):
  $$\text{PPMI}(i, j) = \max\!\left(0,\; 2 \left(\sqrt{\frac{p_{ij}}{p_i\,p_j}} - 1\right)\right)$$
  Em linguagem leiga: $p_{ij}$ é a frequência com que o byte $i$ e o byte $j$ aparecem juntos na janela; $p_i$ e $p_j$ são as frequências individuais de cada byte sozinho. A razão $p_{ij} / (p_i p_j)$ mede quantas vezes mais eles aparecem juntos do que ocorreria por mero acaso (se for `<= 1`, não há associação acima do acaso e vira `0`; se for `> 1`, a raiz quadrada suaviza o excesso sem usar `log()`, evitando erro de $\log(0) = -\infty$).
  Depois executa **SVD** (Decomposição em Valores Singulares — que fatora uma matriz em direções principais ortogonais ordenadas por importância) em `ppmi_f = U_f S_f V_f^T`, obtendo `f_left = U_f sqrt(S_f)` e `f_right = V_f sqrt(S_f)`. Para garantir separação bipartida real ($S_{\text{form}} \perp S_{\text{world}}$), remove os `orth_proj_rank = 16` principais eixos ortográficos de `ppmi_w` usando o projetor ortogonal $P_\perp = I - U_{:,:16} U_{:,:16}^T$, calcula SVD em `P_perp @ ppmi_w @ P_perp` para obter `w_sem`, mistura com um quadro harmônico isotrópico e grava os polos em `byte_form_poles`, `reflex_cap_poles`, `out_form_anchors`, `byte_world_poles`, `out_world_anchors` e `out_bus_anchors`. Finaliza com `heal_all_e8_scars(eng)`.
- **O que muda nos dados / bytes:** Os polos dos 256 bytes deixam de ser apenas geométricos genéricos e passam a incorporar as transições reais de bytes UTF-8, mantendo o vazamento espectral (contaminação cruzada de direções principais entre as duas esferas) entre `S_form` e `S_world` próximo de zero (medido no nosso probe: `form_vs_world_subspace_spectral_cos = 2e-06`).
- **Por que esta etapa é necessária:** Evita armadilhas de simetria no início frio (`step = 0`), faz o sensor de surpresa $s_t$ já nascer calibrado para sequências UTF-8 válidas (ex.: saber que após `0x02` costuma vir `'U'`) e garante que o espaço de significado (`S_world`) não seja dominado por mera ortografia (`S_form`).

#### Etapa 0.5 — Cristalização Zero-Sombra dos Pesos (`UnifiedVoronoiVernierE8Updater._crystallize_initial_layer_state_`)
- **Processo aplicado:** Ao chamar `eng.create_harmonic_native_trainer(...)` (`engine.py:1540`), `ScarFieldHarmonicNativeTrainer.__init__` (`harmonic_native_learning.py:5073-5158`) cria um `UnifiedVoronoiVernierE8Updater` para cada `E8SphericalLinear` não compartilhado e um `SphericalPoleGeodesicUpdater` para cada matriz 2D de polos. Em `_crystallize_initial_layer_state_` (`2129-2265`):
  1. Rotaciona os pesos iniciais pela transformada rápida de Walsh–Hadamard embaralhada pelos sinais determinísticos `±1` de Rademacher (**`FWHT-64`**: um embaralhador ortogonal rápido só com somas e subtrações que espalha picos concentrados igualmente entre todas as coordenadas, evitando erro alto em uma única coluna): `w_rot0 = fwht64_rademacher(unit(weight_sphere), signs) * sqrt(I)`.
  2. Empacota o cristal `Gosset E_8` (`codes_u8` em `uint8` `[O, I//8]`, 1 byte para cada 8 pesos) e as cicatrizes ternárias `{-1, 0, +1}` em `2 bits` por elemento (`a_tern_packed`, `b_tern_packed`).
  3. Calcula a sobra contínua `res_rot0 = w_rot0 - lut_e8[codes_u8] - s_tern_rot0` e quantiza essa sobra dentro da **célula de Voronoi** de cada ponto do cristal `E_8` em um **Vernier inteiro** (`vor_u8_or_i8`: no modo padrão de 4 bits, **nibbles de `4 bits`** representando `[-8..+7]` empacotados 2 por byte com passo `0.16`, ou `int8` de `8 bits` quando a marcha sobe para 8 bits).
  4. Aloca acumuladores de momento quantizados (`mom_q` + `mom_sc_f16` em blocos de 64 canais) e **deleta os tensores contínuos originais** `weight_sphere`, `a_scar`, `b_scar`, `gamma_scar` (`layer.register_parameter(..., None)` nas linhas `2232-2235`).
  5. Substitui `layer.forward` por `_wrapped_forward -> _forward_subvoronoi_impl`.
- **O que muda nos dados / bytes:** No nosso probe com `d=64`, `eng.bus.qkv_e8.weight_sphere` torna-se literalmente `None`; a camada `[196, 128]` passa a viver apenas como `codes_u8 [196, 16]` (`uint8`), `vor_u8_or_i8 [196, 64]` (`uint8`), `a_tern_packed` e `b_tern_packed` (`2-bit`).
- **Por que esta etapa é necessária:** Garante o princípio **Zero-Sombra (`Zero-Shadow`)**: nenhuma cópia secreta `FP32` existe nos bastidores. Tanto o avanço (`forward`) quanto a atualização de aprendizado leem e modificam exatamente os mesmos códigos discretos do cristal + Vernier inteiro + cicatriz ternária.

#### Etapa 0.6 — Inicialização do Estado Constante `SCache` $\mathcal{O}(1)$ por Lote (`ChannelSelectiveKalmanScarBus.init_state`)
- **Processo aplicado:** Antes de processar qualquer sequência, `init_state(bsz, dev)` (`scar_field/proper_time_bus.py:1948-1993`) aloca `KalmanBusState` com 23 buffers de tamanho fixo dependendo apenas de `B` e da geometria do modelo, **nunca** do comprimento `T` da sequência:
  - **16 tensores principais (`71.496 bytes` no probe):** `w_fast [B, G, d_sub, d_key]` zerado (`32.768 B`); `k_prev [B, d_key]` (`512 B`) e `has_prev_key [B]` (`2 B`); `recent_bytes [B, >=64] uint8` (`128 B`); `ring_keys [B, ring_len, d_key]` (`8.192 B`), `ring_vals [B, ring_len, d_bus]` (`8.192 B`), `ring_valid [B, ring_len]` (`32 B`); `proper_time [B]` (`8 B`); `h_origin [B, d_world]` (`512 B`), `has_origin [B]` (`2 B`), `h_prev [B, d_world]` (`512 B`); `repulsive_ring [B, repulsive_len, d_world]` (`4.096 B`); `biorth_keys [B, biorth_slots, d_key]` (`8.192 B`), `biorth_vals [B, biorth_slots, d_bus]` (`8.192 B`), `biorth_salience = -1.0` (`128 B`) e `biorth_valid = False` (`32 B`).
  - **7 tensores auxiliares (`+16.542 bytes` no probe):** `biorth_pend_keys` (`8.192 B`), `biorth_pend_vals` (`8.192 B`), `biorth_pend_sal` (`128 B`) — usados quando `biorth_sync_stride >= 2` — mais `origin_sum_norm` (`8 B`), `origin_count` (`8 B`), `origin_frozen` (`2 B`) e `f2_patch_age` (`8 B`).
- **O que muda nos dados / bytes:** No nosso probe (`B=2, d=64, G=4, d_sub=16, ring_len=16, biorth_slots=16`), `st.total_state_bytes` em `eng.bus.init_state(2)` soma exatamente **`88.038 bytes`** (`71.496` principais + `16.542` auxiliares), e no motor completo com `extra_states` para `num_macro_cycles=2, enable_multihop_buses=True` (`eng.init_state(2).total_state_bytes`) soma exatamente **`176.076 bytes`**, mantendo-se idêntico esteja `T = 32`, `T = 128` ou `T = 1.000.000` (`delta_bytes == 0`).
- **Por que esta etapa é necessária:** Estabelece o contrato físico do `SCache` $\mathcal{O}(1)$ (`delta_bytes == 0` conforme $T$ cresce) e garante isolamento limpo de estado entre lotes independentes.

---

### Fase 1 — Entrada dos Bytes e Percepção Sem Tokenizador

#### Etapa 1.1 — Formatação dos Bytes UTF-8 Brutos e Máscaras (`format_scarfield_chat_turn` / Lote `[B_cand, T]`)
- **Processo aplicado:** Em `scar_field/engine.py:146-153` e `scar_field/tabula_rasa_v10_curriculum.py:1279-1475`, textos de pergunta `q` e resposta `a` têm bytes de controle limpos e são empacotados em UTF-8 puro com delimitadores estruturais:
  `b"\x02User: " + q + b"\n\x03Assistant: " + a + b"\x04\n"`
  (onde `0x02` = STX início de turno, `0x03` = ETX transição para resposta, `0x04` = EOT fim de turno; para casos fora do domínio conhecido, usa-se `0x00` como alvo físico de abstenção). As sequências são preenchidas à direita com espaço ASCII `32` (`0x20`) até o comprimento fixo `T` (preenchimento para formar um retângulo uniforme no lote, chamado no código de *padding*), formando `bx [B_cand, T] int64`, máscara de perda `target_loss_mask [B_cand, T-1]` (`1.0` nos bytes reais e `0.0` no preenchimento `0x20` à direita), máscara opcional fora-do-cone `out_of_cone_mask [B_cand, T]` e metadados `ContrastiveP1BatchMeta` quando há pares conceituais `P1`.
- **O que muda nos dados / bytes:** Texto vira um tensor inteiro `[B_cand, T]` de valores em `0..255` (ex.: nossa string `"2+2?" -> "4"` vira os 27 bytes `[2, 85, 115, 101, 114, 58, 32, 50, 43, 50, 63, 10, 3, 65, 115, 115, 105, 115, 116, 97, 110, 116, 58, 32, 52, 4, 10]`, preenchida com `0x20` nos índices `27..31`), sem qualquer tabela estática de subpalavras.
- **Por que esta etapa é necessária:** Os bytes `<= 4` (`0x00`, `0x02`, `0x03`, `0x04`) funcionam como gatilhos causais lá na frente: `0x02` reinicia o centroide de origem do prompt (`h_origin`), `0x03` congela esse centroide antes da resposta, e `byte <= 4` força fechamento de choque e quebra de pulso conceitual `F2`.

#### Etapa 1.2 — Mineração de Fronteira por Batedores `System 1` (`System1CorpusScoutFleet.select_frontier_indices`)
- **Processo aplicado:** Em `scar_field/s1_scouts.py:219-500`, antes de treinar, os `N_cand` exemplos candidatos passam **apenas** por `engine.frontend(c_bytes)` (gerando `hw_raw` e `surprise`) e por `engine.head.value_judge(hw_raw)` (gerando `v_pred` em `[-1, 1]`). Calcula-se a incerteza do Juiz `u_tok = clamp(1 - |v_pred|, 0, 1)`, a média de surpresa `mean_s`, o pico `top_s` (média do `1/8` superior de surpresas), um detector de janelas degeneradas `is_degen = (non_pad_cnt < 4) | (same_adj > 0.75)` (muitos espaços/repetições) e a nota final:
  `score = mean_s + 0.45 * top_s + 0.15 * mean_u - 2.0 * is_degen`.
  Selecionam-se `(1 - anchor_fraction) * B` janelas de maior fronteira e `anchor_fraction * B` janelas estratificadas (mantendo pares `P1` juntos quando presentes), com `record_curriculum = False`.
- **O que muda nos dados / bytes:** O lote candidato `[N_cand, T]` é filtrado para `[B, T]` mantendo apenas os exemplos ricos em surpresa informacional e descartando janelas vazias/repetitivas (no nosso probe, de 4 janelas incluindo uma só de espaços `0x20`, os Batedores filtraram `degenerate_windows_filtered = 1` e escolheram `[0, 3]`). Nenhum estado do motor principal é alterado.
- **Por que esta etapa é necessária:** Evita gastar computação de fluxo geodésico e atualizações de cristal com trechos triviais ou degenerados, priorizando regiões onde o sensor reflexo `System 1` ainda encontra alta surpresa ou baixa confiança do `Juiz`.

#### Etapa 1.3 — Travamento `[0, 255]` e Normalização dos Polos (`ByteShockFrontEnd.forward`)
- **Processo aplicado:** No início de `step_batch_` (`harmonic_native_learning.py:6258`) -> `ByteShockFrontEnd.forward` (`byte_shock_simplex.py:557-560`), os IDs são garantidos em `[0, 255]` (`ids = byte_ids.long().clamp(0, 255)`) e as tabelas de polos `byte_form_poles [256, d_form]` e `byte_world_poles [256, d_world]` são projetadas exatamente sobre a esfera unitária via `project_rows_to_unit_sphere` (usando divisão por potências de 2 `2^E` de Sterbenz–Dekker). *(Nota: na inferência contínua em `forward_sequence` / `step_byte_raw_scores_device`, `_frontend_causal_with_state` coloca antes até `_max_frontend_causal_span()` bytes de `state.recent_bytes` para manter continuidade causal entre pacotes).*
- **O que muda nos dados / bytes:** Cada linha das matrizes `f_poles [256, d_form]` e `w_poles [256, d_world]` passa a ter norma euclidiana exata `1.000000`.
- **Por que esta etapa é necessária:** Como atualizações incrementais nos polos podem introduzir desvios numéricos minúsculos, normalizar antes de cada leitura garante que toda superposição de ondas comece sobre vetores unitários exatos.

#### Etapa 1.4 — Superposição Causal Multi-Escala de Ondas Esféricas (`multiscale_wave_superpose_fast`)
- **Processo aplicado:** Em `byte_shock_simplex.py:563-565` -> `triton_kernels.py:3309-3422`, para cada posição `t` e cada atraso causal `lag` em `wave_lags` (ex.: `(1, 2, 3, 5, 8, 13)`), soma-se o polo do byte atual com versões deslocadas ciclicamente nos canais (`torch.roll`) dos polos dos bytes anteriores `t - lag`, ponderados por `ngram_weights`:
  $$h_{\text{acc}}[b, t, :] = w_0\,P[\text{ids}[b, t]] + \sum_{\ell \in \text{wave\_lags},\, t \ge \ell} w_{\text{idx}}\,\text{roll}_{\text{shift}}\!\left(P[\text{ids}[b, t - \ell]]\right)$$
  onde `shift = lag * 2` (ou `idx * 2` quando `wave_lags == (1, 2, 3)`). Isso é feito tanto para `f_poles` quanto para `w_poles`.
- **O que muda nos dados / bytes:** O tensor inteiro `ids [B, T]` transforma-se em dois campos contínuos ainda não normalizados: `hf_acc [B, T, d_form]` e `hw_acc [B, T, d_world]`. Cada posição `t` agora carrega a assinatura direcional de sua vizinhança causal de até 13 bytes atrás.
- **Por que esta etapa é necessária:** Sem um deslocamento ortogonal de canais por `lag`, `"ab"` e `"ba"` teriam a mesma soma de vetores (comutatividade). A rotação de canais `roll(shift)` torna a superposição **sensível à ordem causal** sem criar nenhuma tabela posicional separada nem usar tokenizador.

#### Etapa 1.5 — Harmônicos de Fase para Repetições Consecutivas (`enable_repeat_phase`)
- **Processo aplicado:** Em `byte_shock_simplex.py:570-592`, quando `enable_repeat_phase=True`, o código verifica igualdade direta de bytes consecutivos:
  - `rep1 = (ids[:, 1:] == ids[:, :-1])` (2 bytes iguais seguidos em `t >= 1`): soma `0.42 * roll_5(poles)[ids[t]]` em `hf_acc` e `hw_acc`;
  - `rep2 = rep1[:, 1:] * (ids[:, 1:-1] == ids[:, :-2])` (3 bytes iguais seguidos em `t >= 2`): soma `0.38 * roll_13(poles)[ids[t]]`;
  - **Fidelidade exata à linha `588` (`rep3`):** na expressão real executada por `byte_shock_simplex.py:588`, o código computa `rep3 = rep2[:, 1:, :] * (ids[:, 2:-1] == ids[:, 1:-2]).unsqueeze(-1)` (em vez de comparar `ids[:, 1:-2] == ids[:, :-3]`). Como `rep2[:, 1:]` já testa `ids[t] == ids[t-1] == ids[t-2]` para `t >= 3` e `ids[:, 2:-1] == ids[:, 1:-2]` apenas repete a checagem `ids[t-1] == ids[t-2]`, na execução real o termo `0.34 * roll_21(poles)[ids[t]]` dispara **já a partir de 3 bytes consecutivos iguais** em `t >= 3` (embora o nome `rep3` sugira 4 bytes).
- **O que muda nos dados / bytes:** No nosso exemplo `"Assistant"`, no `t=14` (`'s'`) não há repetição; no `t=15` (segundo `'s'`), `rep1 = 1` injeta o harmônico deslocado de `5` canais (`0.42 * roll_5`), diferenciando `"As"` de `"Ass"` em `hf_acc` e `hw_acc` (e em entradas com `"sss"` a partir de `t >= 3`, dispara `rep2` + `rep3`).
- **Por que esta etapa é necessária:** Sem essa fase de comprimento de repetição consecutiva (*run-length*), dígitos ou letras repetidas (ex.: `"80"` vs `"800"`, `"s"` vs `"ss"`) somam vetores muito parecidos e colapsam para direções quase idênticas no barramento de memória, gerando confusão de chaves.

#### Etapa 1.6 — Normalização de Forma e Elevação de Morfema Delimitada (`compute_delimiter_masked_morpheme_span`)
- **Processo aplicado:** Em `byte_shock_simplex.py:594-601` e `333-377`:
  1. `hf` é normalizado para a esfera unitária `S^{d_form-1}`.
  2. Se `morpheme_span_mix > 0` (`0.65` ativo), uma tabela booleana `_get_word_byte_lut` marca `1` apenas para bytes alfanuméricos, `'-'`, `'_'` e UTF-8 multibyte (`>= 128`), e `0` para espaços, quebras de linha, pontuação e controles. O código acumula para trás até `12` bytes dentro da mesma palavra (`alive` zera no primeiro delimitador!), com decaimento `0.92^k` e deslocamento coprimo `7 * k`, normaliza em `m_span` e mistura: `hw = unit(unit(hw_acc) + 0.65 * m_span)`.
- **O que muda nos dados / bytes:** `hf [B, T, d_form]` e `hw [B, T, d_world]` agora estão ambos sobre suas esferas unitárias; em palavras como `"User"` (`t=1..4`) e `"Assistant"` (`t=13..21`), `hw` incorpora a assinatura completa da palavra inteira, mas no `t=5` (`':'`) e `t=6` (`' '`) o acumulador zera limpo.
- **Por que esta etapa é necessária:** Constrói uma representação estável de palavra/identificador inteiro independente de tokenizador fixo e completamente isolada do contexto anterior à fronteira da palavra (mesmo palavras nunca vistas antes como `"Zqxwvkjhgf"` ganham um polo único e sem colisão na esfera de mundo).

#### Etapa 1.7 — Pontuações do Sensor Reflexo, Projeção `Tsallis-1.5` e Surpresa Intrínseca $s_t$
- **Processo aplicado:** Em `byte_shock_simplex.py:606-656` e `161-242`:
  1. Calcula as pontuações locais de previsão do próximo byte `r_scores = clamp(reflex_temp, 2, 24) * (hf[:, :-1].detach() @ unit(reflex_cap_poles).T)` (`[B, T-1, 256]`).
  2. Aplica a projeção na **calota esférica `Tsallis-1.5` (`Entmax-1.5`)** — em linguagem leiga, em vez de usar exponenciais (`e^x`) que dão probabilidade > 0 para todos os 256 bytes, `Tsallis-1.5` encontra geometricamente um corte $\lambda^*$ tal que apenas os bytes acima do limiar recebem probabilidade quadrática $p_i = [0.5(z_i - \lambda^*)]_+^2$ (somando `1.0`), e todos os demais bytes recebem **zero exato (`0.0`)**.
  3. Mede a surpresa bruta da transição: `s_tail_raw = clamp(1.0 - p_local[next_id], 0, 1)`.
  4. Quando `shock_closure_decay > 0` (`0.80`): bytes estruturais de controle (`next_id <= 4`) têm piso mínimo de surpresa `>= 0.82`; além disso, aplica um **fechamento `FIR` (Resposta ao Impulso Finita)** de 1 passo causal — isto é, um filtro de janela finita cuja memória dura exatamente 1 passo (`s_closed[t] = max(s_base[t], 0.80 * s_tail_raw[t-1])`) — para propagar o choque ao byte de fechamento seguinte.
  5. Prende `s_head = 1.0` no índice `t=0`, formando `surprise [B, T]`.
- **O que muda nos dados / bytes:** Gera `surprise [B, T] float32` no intervalo `[0, 1]`. No nosso probe: `t=0` (`0x02`) tem `s=1.0000`; `t=1` (`'U'`) cai para `s=0.0000` (transição já esperada após `0x02`); `t=7` (`'2'`) dispara `s=1.0000` e propaga `0.80 * 1.0 = 0.8000` para `t=8` (`'+'`).
- **Por que esta etapa é necessária:** `surprise` é o sinal de controle central que governa simultaneamente: (a) a quebra de pulsos `F2`, (b) a velocidade do relógio relativístico, (c) a porta de escrita `beta` na memória `SCache`, (d) o desvio `S1/S2/Gate G0` nos macro-ciclos e (e) o peso de importância `1 + 3*s` no erro de treinamento.

#### Etapa 1.8 — Coalescência Causal `F2` em Pulsos Conceituais (`compute_causal_pulse_boundaries` + `causal_coalesce_wave_pool`)
- **Processo aplicado:** Em `byte_shock_simplex.py:658-739` e `380-490`:
  1. `compute_causal_pulse_boundaries` marca quebra de pulso (`is_break = True`) sempre que `surprise >= 0.32` ou `byte_id <= 4` ou a idade do pulso contínuo atinge `f2_max_patch_bytes = 6`.
  2. `causal_coalesce_wave_pool` agrupa causalmente os bytes dentro de cada pulso (sem olhar o futuro, resetando em `is_break`), acumulando para trás com decaimento `0.85^k`, normalizando e misturando na esfera: `hf = unit((1 - 0.35) * hf + 0.35 * hf_pool)` e `hw = unit((1 - 0.35) * hw + 0.35 * hw_pool)`.
- **O que muda nos dados / bytes:** Em trechos previsíveis (`s < 0.32` e sem `is_break`, como `"ser:"` em `t=4..6` ou `t=1..2` `'Us'`), os vetores são fundidos em um pulso conceitual mais denso (`hf_raw`, `hw_raw`), enquanto picos de surpresa (`t=0, 3, 7, 8, 10..25`) iniciam novos pulsos limpos.
- **Por que esta etapa é necessária:** Estende o horizonte efetivo de percepção em trechos rotineiros sem aumentar o custo nem perder causalidade estrita, comprimindo sequências de caracteres previsíveis em vetores conceituais coesos antes de entrarem no fluxo simplético e no barramento.

#### Etapa 1.9 — Fluxo Perceptual Simplético de Cayley–Woodbury (`eng.flow_percept`)
- **Processo aplicado:** Em `harmonic_native_learning.py:6259-6270` -> `cayley_geodesic.py:1484-1521`:
  1. Se `enable_percept_s1_gate=True`, constrói máscara de passos `p_mask [B, T, 2]` (2 passos em `S2`, 1 passo dobrado em `S1`).
  2. Executa 2 iterações (`tau_k = 0.0, 0.5`) da **transformação de Cayley–Woodbury**:
     - Em cada passo, `HorizonCulledSymplecticGenerator` (`cayley_geodesic.py:846-925`) concatena estado condicionante, `hf_raw` e 4 fases harmônicas de `tau_k`, passa pelo operador `base_e8` (que executa `FWHT-64` + cristal `E_8` + Vernier + cicatriz ternária) para gerar `(u_base, v_base)`, e seleciona os `top-4` especialistas locais (`scar_poles`) cuja ressonância `c1_spherical_cap_resonance(cos_sim, kappa)` é estritamente positiva (**poda por horizonte**: se `cos <= kappa`, o ganho é `0.0` exato).
     - Com os fatores combinados `(U, V)` de **posto baixo $r$**, `cayley_woodbury_step` (`294-398`) aplica a rotação ortogonal exata gerada pela **matriz antissimétrica** $\Omega = UV^T - VU^T$:
       $$x_{\text{prox}} = \left(I - \frac{dt}{2}\Omega\right)\left(I + \frac{dt}{2}\Omega\right)^{-1} x$$
       usando a **identidade de Woodbury** para reduzir a inversão de $D \times D$ a um sistema minúsculo $2r \times 2r$ (resolvido na GPU/MPS por 10 passos da **iteração cúbica de Halley** ou `linalg.solve` na CPU). Primeiro transforma `hf` condicionado em `(hw, hf_raw)`, depois transforma `hw` condicionado no novo `(hf, hf_raw)`.
- **O que muda nos dados / bytes:** `(hf_raw, hw_raw)` viram `(hf0 [B, T, d_form], hw0 [B, T, d_world])`. Pela propriedade matemática da transformação de Cayley, o comprimento de cada vetor continua preservado em exato `1.0` sem precisar de normalização adicional, e o passo é **100% reversível algebricamente** trocando `+dt` por `-dt`.
- **Por que esta etapa é necessária:** Permite que forma e significado troquem informação localmente antes de escreverem na memória associativa, mantendo inversão exata para a fase de aprendizado sem guardar ativações na memória.

---

### Fase 2 — Tempo Próprio Relativístico e Barramento `SCache` $\mathcal{O}(1)$

#### Etapa 2.1 — Dilatação do Tempo Próprio Informacional e Rotação `SO(2)` (`apply_relativistic_proper_time_phase`)
- **Processo aplicado:** Em `proper_time_bus.py:2752-2754` e `100-146`:
  1. Calcula o passo do relógio próprio: `ds = 0.02 + 0.98 * surprise.clamp(0, 1)`.
  2. Acumula no tempo: `prop_t = st0.proper_time[:, None] + cumsum(ds, dim=-1)`.
  3. Usando frequências log-espaçadas `inv_freq[j] = 1000^{-j/(D_f/2)}`, aplica uma rotação planar `2x2` (rotação `SO(2)` / Givens) a cada par de canais `(2j, 2j+1)` de `hf0` pelo ângulo `prop_t * inv_freq[j]`.
- **O que muda nos dados / bytes:** Gera `hf_phased [B, T, d_form]` (mesma norma `1.0`, mas fase posicional relativística embutida). No nosso probe: em `t=1` (`s=0.0`), `prop_t` avança só `+0.02` (`1.0000 -> 1.0200`); em `t=7` (`s=1.0`), avança `+1.00` (`2.0211 -> 3.0211`).
- **Por que esta etapa é necessária:** Bytes previsíveis quase não gastam "distância temporal" enquanto choques informacionais avançam rápido o relógio. Isso codifica posição causal preservando norma exata, **ao mesmo tempo em que `hf0` sem rotação é mantido separado** para o endereçamento por conteúdo da etapa seguinte.

#### Etapa 2.2 — Extração Pré-Fase de `(q, k_ctx, v, beta)` e Ligação Causal de 1 Salto (`_extract_qkv_beta`)
- **Processo aplicado:** Em `proper_time_bus.py:2647-2683` e `2757-2775`:
  1. Usa **`hf0` sem fase de tempo próprio** concatenado a `hw0` (`joint = unit(cat(hf0, hw0))`) e projeta via `self.qkv_e8(joint)` (`[B, T, 2*d_key + d_bus + G]`).
  2. Fatia e normaliza para a esfera: consulta `q`, chave bruta `k_raw`, chave contextual mista `k_ctx = unit(0.65 * q + 0.35 * k_raw)`.
  3. Extrai o valor base `v_base` somado a `0.85 * v_shock_hint` (onde `v_shock_hint = unit(out_bus_anchors)[ids]`), normaliza e remodela em `G` subespaços: `v [B, T, G, d_sub]`.
  4. Calcula a porta seletiva por subespaço `chan_gate = 0.65 + 0.35 * raw_g / sqrt(1 + raw_g^2)` e a abertura por surpresa `shock_open = clamp(2.0 * c1_cap(surprise, shock_write_theta), 0, 1)`. O ganho de escrita é `beta = clamp(shock_open * chan_gate, 0, 0.98)` (`[B, T, G]`).
  5. **Ligação causal de 1 salto (`2766-2775`):** pareia a chave do passo anterior `k_ctx[t-1]` (`k_bind[:, 1:] = k_ctx[:, :-1]`) com o valor que chega agora `v[t]` e o ganho `beta[t]`.
- **O que muda nos dados / bytes:** No nosso probe (`shock_write_theta=0.50`), para `t=1..6` (`s <= 0.3571`), `shock_open = 0.0` exato, logo `beta = 0.0000` (nada é gravado na matriz `W_fast`). Já em `t=7` (`'2'`, `s=1.0`), `beta = 0.6830`, gravando o valor `'2'` sob a chave do prefixo `' '` em `t=6`!
- **Por que esta etapa é necessária:** Usar `hf0` (sem rotação temporal) garante que prefixos idênticos (como `"PIN="`) produzam exatamente a mesma chave `k` e consulta `q` a qualquer distância `T -> inf`. A ligação `t-1 -> t` impede que o modelo apenas copie o byte atual e cria indução associativa nativa de 1 salto.

#### Etapa 2.3 — Camada Tier A: Matriz Associativa `W_fast` via Varredura `Chunkwise WY` (`chunkwise_wy_channel_selective_scan`)
- **Processo aplicado:** Em `proper_time_bus.py:946-1065` e `2778-2786`:
  A memória episódica rápida é uma matriz compacta `W_fast` de formato fixo `[B, G, d_sub, d_key]` (regra delta de Widrow–Hoff: $W_t = W_{t-1} + \beta_t (v_t - W_{t-1} k_t) k_t^T$, leitura pré-escrita $y_t = W_{t-1} q_t$). Para calcular todos os `T` passos em paralelo na GPU sem laço sequencial token-a-token, divide-se a sequência em blocos (`wy_chunk_size`), resolve-se o sistema triangular inferior unitário $(I + \text{diag}(\beta)\,\text{tril}(KK^T)) U = \text{diag}(\beta)(V - KW_0^T)$ — onde **`tril(...)`** zera tudo acima da diagonal principal para garantir que o passo $t$ só veja passados $\le t$ — via inversão recursiva em blocos `_fast_block_unit_tril_inv`, obtém-se `kalman_out = Q W_0^T + tril(Q K^T) U` e atualiza-se apenas a matriz final `W_next = W_0 + U^T K`.
- **O que muda nos dados / bytes:** Produz `kalman_flat [B, T, d_bus]` e atualiza `w_final [B, G, d_sub, d_key]`. O tamanho físico em memória de `w_final` não cresce nada com `T` (`Delta bytes = 0`; no probe: `W_FAST_NORM_T32 = 2.5580`, ocupando exatamente os mesmos bytes em `T=32` e `T=128`).
- **Por que esta etapa é necessária:** É o coração do `SCache` $\mathcal{O}(1)$ para associação rápida: armazena associações chave $\to$ valor em tamanho constante independente do comprimento do texto, apagando seletivamente apenas onde há choque (`beta > 0`) sem sobrecarregar nem crescer linearmente com `T`.

#### Etapa 2.4 — Camada Tier B1: Roda Dupla Biortogonal de Longo Horizonte + Behrens–Scharf (`biorthogonal_shock_bank_read`)
- **Processo aplicado:** Em `proper_time_bus.py:2795-3064`, `1127-1346`:
  1. Quando `biorth_slots > 0` (`16` no probe, `64` no treino pesado), chaves `k_bind` de maior saliência (`beta_bind.mean(-1) > biorth_write_thresh`) são inseridas por épocas (`biorth_sync_stride = 16`, sem sincronismo CPU-GPU usando máscara `plen_dev`) nos `M` compartimentos particionados em `biorth_buckets` por hash esférico (deduplicando `cos > 0.92` e substituindo o compartimento de menor saliência).
  2. Na leitura: se houver um **projetor oblíquo** calibrado (`_oblique_projector`), limpa a consulta contra interferências correlacionadas via **Behrens–Scharf** (`qf = qf - (qf @ U_tilde_J) @ U_J^T` — ao contrário da projeção ortogonal de $90^\circ$, o projetor oblíquo zera a interferência ao longo de sua direção inclinada mantendo intacto o sinal útil); depois resolve por bucket o **sistema de Gram SPD** $(K_b K_b^T + \lambda I)\tilde{K}_b = K_b$ (matriz simétrica estritamente positiva e invertível de produtos internos entre chaves) com **7 passos da inversa cúbica de Halley** (`_halley_spd_inv_direct`), obtém chaves duais $\tilde{K}_b$, aplica o portão de calota esférica $C^1$ (`biorth_kappa`) por bucket e lê `biorth_gain * sum(alpha * v_m)`.
- **O que muda nos dados / bytes:** Emite `biorth_out [B, T, d_bus]` e mantém `biorth_keys/vals/salience/valid` (e seus pares pendentes `biorth_pend_*`) com tamanho fixo `[B, biorth_slots, ...]`.
- **Por que esta etapa é necessária:** `W_fast` tem capacidade limitada e pode misturar chaves quase paralelas ao longo de milhares de bytes. A Roda Dupla Biortogonal usa chaves duais $(KK^T + \lambda I)^{-1}K$ para recuperar choques antigos específicos sem interferência cruzada e em tamanho constante de slots.

#### Etapa 2.5 — Camada Tier B2: Anel Sensorial Deslizante com Fase de Tempo Próprio (`sliding_ring_spherical_cap_read`)
- **Processo aplicado:** Em `proper_time_bus.py:2789-2792`, `3065-3075`, `1685-1780`, aplica rotação `SO(2)` de tempo próprio (`key_inv_freq`) em `q` e `k_ctx` gerando `q_ring, k_ring`. Em janelas causais deslizantes de tamanho fixo `ring_len` (`16` ou `48`), calcula similaridade cosseno `q_ring @ k_win`, passa pela ressonância `c1_spherical_cap_resonance(sim, ring_kappa)`, normaliza por `0.5 + sum(ring_w)` e soma ponderado `v_flat`. No final, mantém apenas os últimos `ring_len` pares no estado `st`.
- **O que muda nos dados / bytes:** Produz `ring_out [B, T, d_bus]` e mantém `ring_keys/vals/valid` com comprimento fixo `ring_len`.
- **Por que esta etapa é necessária:** Garante memória sensorial imediata de alta precisão nos últimos `ring_len` pulsos (sensível à distância relativística `prop_t`), complementando a memória de longo alcance de `W_fast` e da Roda Dupla.

#### Etapa 2.6 — Camada Tier C: Cartuchos Universais `.uscar` (`UniversalScarCartridgeStore.query`)
- **Processo aplicado:** Em `proper_time_bus.py:737-855` e `3078`, consulta todos os cartuchos permanentes `.uscar` não apagados (`not c.wiped_0x00`). Quando há `>= 2` cartuchos compatíveis, calcula polos duais $(P P^T + \lambda I)^{-1} P$ via Halley, calcula o portão de ressonância dobrado e limitado em `[0, 1]` exatamente como `min((2.0 * c1_cap(raw_cos, kappa)).clamp(0.0, 1.0), (2.0 * c1_cap(dual_coord, 0.35)).clamp(0.0, 1.0))` (`proper_time_bus.py:771, 780, 784`, sendo zero exato quando `h_world == 0` ou fora do cone) e projeta `hw @ A_c^T @ B_c^T`. Em `T = 0` (antes da fase de sono), a lista está vazia e retorna zeros exatos.
- **O que muda nos dados / bytes:** Emite `uscar_out [B, T, d_bus]` e `uscar_res [B, T]` (no probe inicial antes do sono, ambos são `0.0` exato; após a Etapa 6.4 de sono, passam a contribuir para domínios consolidados).
- **Por que esta etapa é necessária:** Permite injetar conhecimento enciclopédico ou de domínio em cartuchos modulares destacáveis que podem até ser apagados cirurgicamente (`wipe_gdpr_0x00_`) sem alterar os pesos centrais do cristal.

#### Etapa 2.7 — Camada Tier D: `Tri-Compass`, `GoldenSlice P_perp_lang` e Saturação com Preservação Exata de Zero (`bus_ctx`)
- **Processo aplicado:** Em `proper_time_bus.py:2236-2422`, `2685-2726` e `3081-3150`:
  1. `compute_causal_origin_sequence` varre `ids` em blocos de 512 usando **soma prefixada paralela de Hillis–Steele** com escala $2^E$ (algoritmo que calcula somas acumuladas em saltos dobrados `1, 2, 4, 8...` completando 512 passos em apenas 9 etapas paralelas): ao ver `0x02` (STX), zera o acumulador; ao ver `0x03` (ETX), congela o centroide do pedido (`h_orig_seq [B, T, d_world]`).
  2. Calcula as 3 direções da **bússola `Tri-Compass`**:
     - `Delta_local = h_world - h_prev` (velocidade local instantânea);
     - `Delta_origin = project_lang_free(h_world - h_orig_seq)` (desvio centrado na origem do prompt);
     - `Delta_goal = project_lang_free(goal_w - h_world)` (direção rumo ao objetivo sintetizado pelas camadas A/B/C), onde `project_lang_free(x) = x - (x @ U_lang) @ U_lang^T` remove o subespaço superficial de idioma `golden_u_lang` (`GoldenSlice`).
  3. Concatena `(Delta_local, Delta_origin, Delta_goal)`, normaliza na esfera e passa por `tri_compass_e8` gerando `tri_out`.
  4. Funde todas as 5 camadas por `tier_mix`:
     `raw_bus = tm[0]*(kalman_flat / sqrt(G)) + biorth_out + tm[1]*ring_out + tm[2]*uscar_out + 0.10*tm[3]*tri_out`
  5. Aplica **saturação com preservação exata de zero** (`3149`):
     $$\text{bus\_ctx} = \text{raw\_bus} \cdot \left(1 + \|\text{raw\_bus}\|_2^2\right)^{-1/2}$$
  6. Atualiza o `repulsive_ring` circular no estado `KalmanBusState`.
- **O que muda nos dados / bytes:** Emite `(hf_phased, bus_ctx [B, T, d_bus], uscar_res, new_state)`. Observe no nosso probe: em `t=0`, onde a memória ainda não recebeu associações, `|bus_ctx| = 0.0072` (quase zero, sem ruído normalizado falso); após choques reais (`t=9`, `t=17`, `t=23`), `|bus_ctx|` sobe para `0.1283`, `0.2271`, `0.3689`.
- **Por que esta etapa é necessária:** Se o código dividisse `raw_bus` pela sua norma (`x / ||x||`), qualquer resíduo numérico de memória vazia viraria um vetor aleatório de comprimento `1.0` e poluiria a decisão de vácuo `0x00`. A saturação $x / \sqrt{1+\|x\|^2}$ mantém o vácuo em `0.0` exato e os vetores ativos limitados em `(-1, 1)`. Já o `Tri-Compass + GoldenSlice` remove viés de idioma/superfície ao medir direção semântica.

---

### Fase 3 — Macro-Ciclos Adaptativos `S1 / S2 / Gate G0` e Roteamento `MoS`

#### Etapa 3.1 — Escalonamento Pós-Barramento `S1 -> S2` e Máscaras `Gate G0` (`_effective_s2_surprise` & `build_scout_g0_step_mask`)
- **Processo aplicado:** Em `harmonic_native_learning.py:6280-6293` -> `engine.py:730-782` e `s1_scouts.py:57-93`:
  1. `_effective_s2_surprise` avalia provisoriamente a cabeça de saída (`head.forward_scores(hf_phased, hw0, bus_ctx)`) e aplica `tsallis15_spherical_cap_probs`. Mede a **margem epistêmica** `margin = p_(1) - p_(2)` (a distância entre a probabilidade da 1ª aposta e a da 2ª aposta: se as duas estão quase empatadas, há dúvida genuína). Onde `margin < uncertainty_margin_thresh` (`0.22`), o sistema eleva a surpresa efetiva para `max(surprise, s2_surprise_theta + 1e-4)` (`0.4501`), escalando de raciocínio rápido `S1` para profundo `S2`.
  2. `step_mask [B, T, s2_steps]` define quantos subpassos cada byte executa no ciclo 0 (`[1.0, 1.0]` em `S2`; `[2.0, 0.0]` em `S1`).
  3. `extra_mask [B, T, s2_steps]` habilita **`Gate G0`** (`allow_full_bypass=True` quando `scout_g0_theta > 0`): bytes com `eff_surp < 0.18` recebem máscara **`[0.0, 0.0]`**, pulando inteiramente os fluxos extras sem girar o vetor.
- **O que muda nos dados / bytes:** No nosso probe, `t=1` (`'U'`, `eff_s=0.0`) recebe `sm=[2.0, 0.0]` e `em=[0.0, 0.0]` (bypass `G0` total!); já `t=3` (`'e'`) tinha surpresa inicial `0.3571 < 0.45`, mas por baixa margem pós-bus foi promovido a `eff_s=0.4501`, recebendo `sm=[1.0, 1.0]` e `em=[1.0, 1.0]`.
- **Por que esta etapa é necessária:** Economiza computação em bytes previsíveis (`Gate G0` e `S1`) e garante profundidade completa (`S2`) sempre que houver surpresa alta ou dúvida entre os dois bytes candidatos mais prováveis.

#### Etapa 3.2 — Macro-Ciclo 0 e Multi-Saltos `1..M-1` (`ReversibleSymplecticCayleyFlow` + `ReversibleBlockCayleyHarmonicMixer` + `extra_buses`)
- **Processo aplicado:** Em `harmonic_native_learning.py:6310-6370`, `231-383`:
  1. Ciclo 0: executa `eng.flow(hf_phased, hw0, bus_ctx, num_steps=s2_steps, step_mask=step_mask)` seguido por `eng.cycle_mixers[0](hf_f0, hw_f0, bus_ctx)`.
  2. Dentro de `ReversibleBlockCayleyHarmonicMixer.forward` (`310-383`): faz um meio-passo sobre `h_world` condicionado em `(h_form, bus_ctx)` e depois um meio-passo sobre `h_form` condicionado no novo `(hw_mid, bus_ctx)`. Em cada meio-passo, `gen_w_e8` / `gen_f_e8` geram fatores de Cayley por blocos de 32 canais e um portão de calota `C^1` (`dt_gate = 0.35 + 0.95 * c1_cap`); aplica `FWHT-64`, gira cada bloco via `cayley_woodbury_step` e aplica `FWHT-64` inversa ($H_{64}^T \cdot \text{BlockCayley}(+dt) \cdot H_{64}$).
  3. Se `num_macro_cycles > 1` e `extra_buses` estiver ativo: para cada ciclo extra `m`, executa `extra_buses[m].forward_sequence`, mistura o novo barramento com o anterior usando `extra_bus_hop_gates[m]` (`cur_bus = max(0, 1 - |g_hop|) * prev_bus + g_hop * raw_bus_m`), e aplica `extra_flows[m]` (com `extra_mask` / `Gate G0`) + `cycle_mixers[m+1]`.
  4. **Memória $\mathcal{O}(1)$:** `del hf_f0, hw_f0` descarta as ativações intermediárias de fluxo; `bus_hops` guarda apenas referências leves aos módulos, tensores `[B, T, d_bus]` do barramento (`bus_ctx`, `cur_bus`, `prev_bus_m`, `raw_bus_m`), `[B, T, s2_steps]` das máscaras e `[B, T]` de `prop_m` — **zero cópias `[B, T, D]` de `hf` ou `hw`**.
- **O que muda nos dados / bytes:** `(hf_phased, hw0)` evoluem sobre suas esferas unitárias até `(hf_cur [B, T, d_form], hw_cur [B, T, d_world])`, mantendo norma exata `1.0`.
- **Por que esta etapa é necessária:** Os `flows` fazem acoplamento geodésico de **posto baixo** controlado por especialistas locais, enquanto os `cycle_mixers` fazem mistura harmônica de **posto completo** por blocos de 32 canais no domínio de Walsh–Hadamard (sem gargalo estreito entre os canais de cada bloco) — ambos 100% reversíveis sem armazenar ativações intermediárias de fluxo para o passo de aprendizado.

#### Etapa 3.3 — Roteamento Dinâmico no Banco de Especialistas `MoS` (`MoSGeodesicDomainBank.forward`)
- **Processo aplicado:** Em `harmonic_native_learning.py:6371-6372` -> `elastic_mos.py:1922-2006` e `1545-1587` (ativo a partir da fase em que `mos_domain_bank` está montado e habilitado):
  1. Calcula a similaridade cosseno entre `hw_cur` e o polo de domínio de cada especialista (`"prose"`, `"reasoning"`, `"code"`, `"epistemic"`), aplicando `c1_spherical_cap_resonance(cos_sim, horizon_kappa)`.
  2. Mantém apenas os `top_k` especialistas por linha (`top_k=2`), zerando exatamente os demais (`0.0` vazamento fora do cone).
  3. Para cada especialista ativo (`gate > 0`): quantiza suas 4 matrizes de fatoração em ternários `{-1, 0, +1}` (`quantize_ternary_pure`), constrói geradores de Cayley modulados por `gate * gamma / sqrt(D*r)` e gira primeiro `hf_cur` e depois `hw_cur` via `cayley_woodbury_step(..., dt=1.0)`.
- **O que muda nos dados / bytes:** Apenas as posições ativadas dentro do cone de até `top_k` domínios têm `(hf_cur, hw_cur)` rotacionados na esfera; posições fora do cone permanecem intocadas.
- **Por que esta etapa é necessária:** Especializa dinamicamente o processamento geométrico por domínio conceitual usando apenas fatores ternários compactos de posto baixo e sem degradar domínios não selecionados.

---

### Fase 4 — Decisão na Cabeça Esférica e Cálculo Analítico das Discrepâncias

#### Etapa 4.1 — Pontuação na Cabeça Esférica e Juiz (`SphericalCapSimplexHead.forward_scores` & `value_judge`)
- **Processo aplicado:** Em `harmonic_native_learning.py:6374-6377` -> `byte_shock_simplex.py:948-1461`:
  1. `prepare_world_state(hw_cur)`: se houver base de interferência `world_jammer_basis` calibrada, projeta fora o modo comum amortecido de fim de turno (`unit_2e(hw - alpha * (hw @ U_J^T) @ U_J)`) gerando `hw_eff` e cache para reversão exata.
  2. `prepare_bus_state(cur_bus)`: equalização suave com preservação exata de zero `bc_eff = bc / sqrt(tau^2 + ||bc||^2)` quando `bus_score_norm_tau > 0`.
  3. `compute_vacuum_support`: mede o maior cosseno de mundo `cos_w_max` e de barramento `cos_b_max` sobre os bytes `1..255`. No modo ativo `"world_gated"`, calcula um portão cúbico suave $w_{\text{coh}} = u^2(3-2u)$ sobre `cos_w_max` e arbitra `max_w_cos = max(cos_w_max, eff_bus_sup)` com sensibilidades analíticas `(w_sens, b_sens)`.
  4. `forward_scores`: combina `comb = mw[0]*cos_f + mw[1]*cos_w + mw[2]*cos_b`. Se `enable_adaptive_cap=True`, calcula a margem `margin8` entre o melhor e a média dos 8 melhores candidatos e ajusta a temperatura efetiva `eff_temp = clamp(temp_scale / (1 + cap_adapt_gain / (1 + 6*margin8)), 1, 28)`, emitindo `scores = eff_temp * comb` (`[B, T, 256]`).
  5. `value_judge(hw_cur)`: calcula o produto interno `<hw_cur, unit(value_pole)>`, emitindo `v_pred [B, T]` em `[-1, +1]`.
- **Nota do caminho de inferência interativa (`step_byte_interactive_device`, `engine.py:2337-2610`):** Na geração byte a byte, após obter `scores`, o motor subtrai penalidades do anel repulsivo anti-repetição, projeta `probs` por `Tsallis-1.5` e compara `max(max_w_cos, uscar_res)` com o limiar `eff_vac_kappa = max(vacuum_kappa, 4.25 / sqrt(max(256, min(d_world, d_bus))))` (`0.265625` em `d=64..256`). Se estiver abaixo (e `require_world_support=True`), emite **`action_byte = 0x00` (abstenção física)**. Se estiver dentro do cone mas `p1 - p2 < 0.22`, os batedores executam avanço especulativo de 2 passos **`Ghost-Jump`** (`ghost_jump_lookahead_step`) nos top-3 candidatos e escolhem pelo placar combinado com `V(h_world)`.
- **O que muda nos dados / bytes:** Produz `scores [B, T, 256]`, `max_w_cos [B, T]`, detalhes de suporte `vac_support` e `v_pred [B, T]`. No nosso probe, no caso fora do cone (`sample_ooc` no byte `0x00`), `max_w_cos` caiu para `0.2362 < 0.265625`.
- **Por que esta etapa é necessária:** Unifica os três espaços (`S_form`, `S_world`, `SCache`) em pontuações calibradas por margem, enquanto separa claramente quando há suporte físico no cone de conhecimento e quando o modelo deve se abster em `0x00`.

#### Etapa 4.2 — Discrepância Primária `Tsallis-1.5` Fenchel–Young e Âncoras de Forma (`step_batch_` linhas `6384-6493`)
- **Processo aplicado:** Sob `assert not torch.is_grad_enabled()`, alinha `sc_pred = scores[:, :-1]` com `next_ids = ids[:, 1:]` e calcula a perda convexa **Fenchel–Young associada ao `Tsallis-1.5`** (`tsallis15_fenchel_young_loss`):
  $$\text{per\_tok\_cap} = \max\!\left(0,\; \Omega^*(z) - z_{\text{verdadeiro}} + \frac{4}{3}\right), \qquad \Omega^*(z) = \lambda^* + \frac{2}{3}\sum_{v=0}^{255} p_v^{3/2}$$
  Em linguagem leiga: $\Omega^*(z)$ é o valor de energia convexa da distribuição esparsa `Tsallis-1.5` (onde $\lambda^*$ é o corte da calota e $p_v$ são as probabilidades já projetadas, quase todas `0.0`); quanto maior a pontuação $z_{\text{verdadeiro}}$ do byte real frente à energia da calota, menor o erro, zerando exatamente quando $p_{\text{verdadeiro}} = 1$. Pondera por surpresa e máscara de bytes reais (`surp_w = (1 + 3 * surprise[:, 1:]) * clean_tmask`), obtendo `loss_cap` e o gradiente analítico exato `d_scores = (probs_cap - y_oh) * (surp_w / mean(surp_w))`. Em seguida, atualiza diretamente `cap_adapt_gain`, `temp_scale` e `mix_weights` de `head`, atualiza `out_form_anchors` via `step_tangent_`, e executa o recuo analítico (`backward_world_state`) gerando `ghf_cap`, `ghw_cap` e a parcela inicial de `gbus_eff`.
- **O que muda nos dados / bytes:** Produz `d_scores [B, T-1, 256]`, `ghf_cap`, `ghw_cap` e `gbus_eff`, e já atualiza os parâmetros escalares da cabeça e a matriz `out_form_anchors`.
- **Por que esta etapa é necessária:** Substitui qualquer fita de derivação automática pela derivada geométrica exata da calota esparsa, dando peso `1 + 3*surprise[:, 1:]` maior às previsões difíceis (como prever o próximo byte de alta surpresa) e zero peso ao preenchimento `0x20` (`clean_tmask = 0`).

#### Etapa 4.3 — Lookahead `Ghost-Jump` (`t -> t+2`) e Calibração do Crítico `Juiz` (`6498-6512`)
- **Processo aplicado:** Para sequências com `seq_len > 2`, compara o estado de mundo no topo `hw_cur[:, :-2]` com o estado perceptual dois passos à frente `hw0[:, 2:]` (`loss_gj = mean(1 - <hw_cur[:-2], hw0[2:]>)`) e injeta `-0.20 * hw0[:, 2:]` em `ghw_aux[:, :-2]`. Logo depois, define o alvo do Juiz `target_v = clamp(1 - 2*surprise[:, 1:], -1, 1)` (`+1` quando a surpresa é `0`, `-1` quando a surpresa é `1`), mede `err_v = v_pred[:, :-1] - target_v`, atualiza `eng.head.value_pole` via `step_tangent_` e adiciona `0.30 * err_v * value_pole` em `ghw_aux[:, :-1]`.
- **O que muda nos dados / bytes:** Preenche `ghw_aux [B, T, d_world]`, atualiza `value_pole` na esfera e gera `loss_ghost_jump` e `loss_judge`.
- **Por que esta etapa é necessária:** O termo `Ghost-Jump` alinha o estado atual de mundo para antecipar o conceito dois passos à frente, enquanto o `Juiz` aprende a prever antecipadamente o nível de surpresa que o sistema vai encontrar — permitindo aos Batedores `S1` decidir quando vale a pena escalar ou prospectar.

#### Etapa 4.4 — Alinhamento Cross-Lingual Opcional (`paired_translation_ids`, `6515-6521`)
- **Processo aplicado:** Quando o lote traz uma tradução pareada (`paired_translation_ids != None`), roda `eng.forward_sequence` na sequência traduzida obtendo `pool_b = unit(mean_t(h_world_b))`, mede `loss_align = mean(1 - <pool_a, pool_b>)` e soma `-(0.50 / seq_len) * pool_b` em `ghw_aux`. Quando não há par traduzido no lote, `loss_align = 0.0`.
- **O que muda nos dados / bytes:** Aproxima o centroide médio de `h_world` de uma mesma frase escrita em idiomas diferentes dentro de `ghw_aux`.
- **Por que esta etapa é necessária:** Faz o espaço `S_world` representar o significado independente do idioma usado na entrada (`S_form`).

#### Etapa 4.5 — Contração da Margem Física de Vácuo `0x00` (`out_of_cone_mask`, `6523-6559`)
- **Processo aplicado:** Quando `clean_ooc` marca posições fora do domínio conhecido (`out_of_cone_mask > 0`) e `eff_vk > 0`, calcula o excesso `excess = clamp(max_w_cos - (eff_vk - 0.05), min=0) * clean_ooc`, obtendo `loss_vacuum = sum(excess^2) / denom_vac`. Em seguida, usando as sensibilidades analíticas `(w_sens, b_sens)` e os índices dos polos mais próximos `(best_w_idx, best_b_idx)`, empurra `hw_eff` (`ghw_cone_eff`), `bc_eff` (`gbus_eff`, apenas na direção tangente `wb_tan_vac`) e acumula em `g_ww_tot` e `g_wb_tot` para afastar as âncoras vencedoras falsas.
- **O que muda nos dados / bytes:** Acumula em `ghw_cone_eff`, `gbus_eff`, `g_ww_tot` e `g_wb_tot` para todas as posições marcadas como fora do cone.
- **Por que esta etapa é necessária:** Garante que sequências desconhecidas ou inventadas (como `"Zqxwvkjhgf"`) tenham seu maior cosseno de suporte comprimido abaixo do limiar de vácuo `eff_vac_kappa`, fazendo o sistema se abster em `0x00` em vez de alucinar resposta.

#### Etapa 4.6 — Suporte Bidirecional Dentro do Cone (`In-Cone`, `6560-6602`)
- **Processo aplicado:** Quando `in_cone_support_weight > 0` (`0.12`) e `next_ids != 0` (bytes válidos dentro do cone, fora de `0x00` e do preenchimento), garante que tanto o cosseno do estado de mundo quanto o do barramento com o polo do byte correto (`<hw_eff, ww[next_id]>` e `<bc_eff, wb[next_id]>`) atinjam os alvos mínimos acima de `eff_vac_kappa` (`inc_w_tgt` e `min(0.60, eff_vk + 0.14)`). Mede os déficits `(def_w, def_b)` em `loss_in_cone`, injeta os termos negativos em `ghw_cone_eff` e `gbus_eff`, executa o recuo analítico por `head.backward_world_state` (`-> ghw_cone`) e `head.backward_bus_state` (`-> gbus`), e realiza uma única atualização coalescida em `out_world_anchors` e `out_bus_anchors` via `step_tangent_`.
- **O que muda nos dados / bytes:** Produz `ghw_cone`, `gbus` final no topo e atualiza as matrizes de âncoras `out_world_anchors` e `out_bus_anchors` na esfera.
- **Por que esta etapa é necessária:** Sem suporte mínimo dentro do cone, o critério conservador de vácuo `0x00` poderia rejeitar até respostas verdadeiras em bytes difíceis; esta etapa sustenta as respostas válidas estritamente acima do limiar enquanto a Etapa 4.5 empurra o desconhecido para baixo dele.

#### Etapa 4.7 — Regularizador Repulsivo Multi-Atraso `Anti-Loop` (`6604-6633`)
- **Processo aplicado:** Quando `antiloop_weight > 0` (`0.05`) e `seq_len > 5`, avalia os atrasos `lags = (4, 8, 12, 16)`: sempre que dois bytes diferentes em `next_id[t] != next_id[t - lag]` possuem estados de mundo excessivamente parecidos (`<hw[t], hw[t - lag]> > 0.90`), calcula a perda `loss_antiloop` e a derivada analítica suave $C^1$ da repulsão, acumulando `g_sim * hw_lag` em `ghw_al[:, lg:-1]`.
- **O que muda nos dados / bytes:** Gera `ghw_al [B, T, d_world]` apenas nas posições que apresentam colapso de repetição cíclica com `sim > 0.90`.
- **Por que esta etapa é necessária:** Impede que a trajetória na esfera caia em atratores cíclicos (repetir frases em laço durante geração contínua).

#### Etapa 4.8 — Geometria Contrastiva Biortogonal `P1` (`compute_biorthogonal_contrastive_p1_discrepancies`, `6635-6652`)
- **Processo aplicado:** Quando `p1_meta` é fornecido (`contrastive_biorth_p1.py:179-283`), extrai `(u_world, u_form)` nos índices de gatilho de cada turno e aplica atração/repulsão dupla (`Pull-Push`) com margens suaves $C^1$:
  - Na esfera `S_world`: aproxima pares que compartilham o mesmo `concept_id` e repele conceitos diferentes (`kappa_sep = 0.12`, negativo mais próximo `kappa_hard = 0.22`);
  - Na esfera `S_form`: aproxima amostras do mesmo `lang_id` e separa idiomas distintos.
  Escala por `0.45`, gerando `ghw_p1_scaled` e `ghf_p1_scaled` (quando `p1_meta` é `None`, ambos ficam em `0.0`).
- **O que muda nos dados / bytes:** Gera `ghw_p1_scaled` e `ghf_p1_scaled` e métricas `p1_stats`.
- **Por que esta etapa é necessária:** Impõe separação limpa entre **o que é dito** (`S_world` invariante a idioma) e **como é dito** (`S_form` sensível ao idioma/registro).

#### Etapa 4.9 — Fusão Tangente Biortogonal Livre de Conflitos (`biorthogonal_conflict_free_tangent_merge`, `6654-6680`)
- **Processo aplicado:** Em `harmonic_native_learning.py:6654-6680` -> `macro_scout_fleet.py:366-438`, os múltiplos ramos `[ghw_cap, ghw_aux, (ghw_cone), ghw_al, ghw_p1_scaled]` (e `[ghf_cap, ghf_p1_scaled]`) são fundidos sobre o plano tangente $T_{w_0} S^{D-1}$:
  1. Filtra ramos ativos (`norm > max(1e-4 * max_norm, 1e-8)`).
  2. Remove conflitos par a par: sempre que `<surg_i, orig_j> < 0` (objetivos puxando em direções opostas), projeta fora a componente conflitante (`surg_i -= (<surg_i, orig_j> / ||orig_j||^2) * orig_j`).
  3. Projeta no espaço tangente da esfera.
  4. Monta a matriz de Gram normalizada $G = \hat{U}\hat{U}^T$ e resolve o sistema dual regularizado $((1 - 0.12)G + 0.12 I) c_{\text{dual}} = \text{act}_f$ (`c_dual` em `[0, 1.5]`), retornando `sum_m c_dual[m] * surg[m]`, seguido de projeção tangente final em `hf_cur` e `hw_cur`.
- **O que muda nos dados / bytes:** Múltiplos vetores de discrepância concorrentes tornam-se um único par de discrepâncias tangentes livres de cancelamento mútuo: `ghf [B, T, d_form]` e `ghw [B, T, d_world]`.
- **Por que esta etapa é necessária:** Somar ou fazer média simples `1/M` de vários objetivos faz com que objetivos ortogonais sejam diluídos ou que objetivos conflitantes (ex.: empurrar `0x00` vs. prever próximo byte) se anulem. A fusão biortogonal preserva a componente construtiva de cada objetivo sem diluição `1/M`.

---

### Fase 5 — Reversão Analítica $\mathcal{O}(1)$ e Atualização de Cristais, Vernier e Polos

#### Etapa 5.1 — Reversão e Atualização do Banco `MoS` (`MoSGeodesicDomainBank.invert_and_local_credit`, `6687-6696`)
- **Processo aplicado:** Se `mos_domain_bank` estiver montado e ativo (`elastic_mos.py:2804-2989`):
  1. `invert_bank` reverte cada especialista ativo na ordem inversa aplicando `cayley_woodbury_step(..., -dt = -1.0)`, recuperando `(hf_in, hw_in)` e `routed_gates`.
  2. Em fatias de `2048` linhas, `invert_and_local_credit_rows` usa `_invert_and_cayley_adjoint_halfstep` nos passos de mundo e forma. Como os fatores dos especialistas são quantizados em ternário `{-1, 0, +1}`, o **recuo analítico** usa a **derivada racional suave $C^1$ sem `STE`** (`rational_c1_ternary_riemannian_pullback`, `e8_lattice.py:680-738`), derivada exata de $\tilde{q}(z) = z^3 / (\tau^2 + |z|^3)$ ($\tau = 0.68$):
     $$\psi'(z) = \frac{3\tau^2 z^2}{(\tau^2 + |z|^3)^2}$$
     projetada no espaço tangente $\langle \nabla_w, w \rangle = 0$.
  3. Diferencia a porta de calota `c1_spherical_cap_resonance` em relação a `domain_pole` e `horizon_kappa`, somando `ghw_gate` em `ghw_in`.
  4. `step_no_grad_` atualiza os 6 planos de cicatriz e `domain_pole` via retração exponencial (`riemannian_exp_retract_2d`) e os escalares `gamma_form`, `gamma_world` e `horizon_kappa`.
- **O que muda nos dados / bytes:** `(hf_top, hw_top)` retornam exatamente ao estado pré-`MoS`, `(ghf, ghw, gbus)` recebem as discrepâncias propagadas e os especialistas ativados são atualizados localmente.
- **Por que esta etapa é necessária:** Substitui o atalho inconsistente do `STE` (que finge derivada `1` para uma função degrau) por uma derivada tangente suave e real na esfera, e recupera o estado exato de entrada para o próximo bloco abaixo sem guardar ativações.

#### Etapa 5.2 — Reversão do Misturador Harmônico por Blocos (`ReversibleBlockCayleyHarmonicMixer.invert_and_local_credit`, `6701-6708`)
- **Processo aplicado:** Ao percorrer cada ciclo em `reversed(bus_hops[freeze_cut:])`, primeiro desfaz o `ReversibleBlockCayleyHarmonicMixer` (`harmonic_native_learning.py:549-632`) — **ANTES de atualizar qualquer peso!** Desfaz primeiro o meio-passo de `h_form` e depois o de `h_world` aplicando `_apply_block_cayley_harmonic(..., inverse=True)` ($H_{64}^T \text{BlockCayley}(-dt) H_{64}$). Em `_halfstep_local_discrepancy` (`399-546`), sob escala conjunta Sterbenz–Dekker $2^E$, calcula o ponto médio `0.5 * (h_in + h_out)` no domínio `FWHT-64`, extrai `(du_s, dv_s, d_dt_s, grad_kappa)`, executa `gen_f_e8.accumulate_analytic_bwd` e `gen_w_e8.accumulate_analytic_bwd`, acumulando `gz` em `ghf`, `ghw` e `gbus`, e empacotando os pares `m_cred["pair_f"]`, `m_cred["pair_w"]`, `g_kap_f` e `g_kap_w` para atualização posterior.
- **O que muda nos dados / bytes:** Reconstrói `(hf_flow_out, hw_flow_out)` exatos a partir de `(hf_top, hw_top)` (`erro < 1e-6`), propaga `(ghf, ghw, gbus)` e prepara os pares de atualização do misturador sem ainda alterar seus pesos.
- **Por que esta etapa é necessária:** Se os pesos de `gen_f_e8` ou `gen_w_e8` fossem alterados antes de inverter o misturador, o inverso não desfaria o mesmo giro feito na ida e corromperia o estado que entra no fluxo abaixo.

#### Etapa 5.3 — Reversão Simplética do Fluxo (`ReversibleSymplecticCayleyFlow.invert_and_local_credit`, `6766-6774`)
- **Processo aplicado:** Em `cayley_geodesic.py:1550-1675`, desfaz o fluxo do último passo `k = K-1` até `0`:
  - Em `_invert_and_cayley_adjoint_halfstep` (`1335-1442`), usa a **conjugação exata da álgebra de Lie simplética** $M_{\text{fwd}}^{-T} = J M_{\text{rev}}^{-1} J^T$ — onde $M_{\text{rev}} = I - \frac{dt}{2} Q^T P$ é invertido em 10 passos de Halley e $J$ apenas troca e inverte o sinal entre as duas metades de $[P, Q]$. Em termos práticos, isso significa que a mesma inversa matricial $[N, 2r, 2r]$ que desfaz o passo no tempo também calcula a propagação do erro para trás em **uma única resolução simultânea** `[N, 2r, 2]`: entrega juntos o estado anterior `x_prev = y + dt * U V_sol` e o gradiente `grad_x = gy + U Z_sol`.
  - A partir do ponto médio `0.5 * (x_prev + y)`, extrai `[gu, gv]` pela **identidade exata de Posto 2 no ponto médio** (como o gerador $\Omega = UV^T - VU^T$ é construído apenas pelos dois blocos de posto baixo $U$ e $V$, a derivada em relação a ambos depende somente da média entre entrada e saída do passo, sem precisar guardar estados internos).
  - `analytic_bwd` (`1070-1281`) propaga as discrepâncias para os `top-4` especialistas localizados (`scar_poles`, `scar_u`, `scar_v`, `scar_kappa`, `scar_strength`) e para `base_e8.accumulate_analytic_bwd`, salvando `(raw_unit, gy_2d)` em `f_cred`.
- **O que muda nos dados / bytes:** Recupera exatamente `(f_cred["hf_in"], f_cred["hw_in"])` e propaga `(f_cred["ghf_in"], f_cred["ghw_in"], f_cred["grad_bus"])`, armazenando apenas os pares de atualização em `f_cred`.
- **Por que esta etapa é necessária:** Permite atravessar múltiplos passos simpléticos e múltiplos macro-ciclos com memória $\mathcal{O}(1)$ de ativações e exatidão numérica `< 1e-6`.

#### Etapa 5.4 — Sonda de Sela e Atualização Pós-Inversão dos Pesos do Ciclo (`6777-6811`)
- **Processo aplicado:** Somente **depois** que tanto o misturador quanto o fluxo daquele ciclo já foram invertidos:
  1. Atualiza `mix_mod.gen_f_e8` e `mix_mod.gen_w_e8` via `step_local_` com `m_cred["pair_f"]` / `m_cred["pair_w"]` e ajusta `cap_kappa_f/w`.
  2. Chama `_apply_flow_updates_` (`6075-6225`) sobre `flow_mod`: atualiza `scar_poles` (via `SphericalPoleGeodesicUpdater`), `scar_u`, `scar_v` (mantendo ortogonalidade entre eles), `scar_kappa`, `scar_strength` e `base_e8` (via `UnifiedVoronoiVernierE8Updater`).
  3. **Sonda de sela (`_compute_generator_base_e8_saddle_probe`, `5955-6072`):** quando `tau_base == 0` e `gamma_scar == 0` (ou em sela `|tau|, |gamma| < 0.05`, onde a escala zerada impediria qualquer gradiente de passar), calcula uma sonda virtual de Cayley com `tau = 1.0` para obter uma direção tangente válida e destravar a camada da sela imediatamente.
  4. Atualiza `(hf_top, hw_top) = (f_cred["hf_in"], f_cred["hw_in"])`, `(ghf, ghw)` e `gbus_here = gbus + f_cred["grad_bus"]`.
- **O que muda nos dados / bytes:** Os pesos `E8` e os polos especialistas daquele ciclo são atualizados de forma imediata e estável, sem corromper o estado invertido.
- **Por que esta etapa é necessária:** Mantém a ordem estrita "inverter primeiro, atualizar depois" e garante que nenhum gerador fique preso permanentemente em escala zero (`tau = gamma = 0`).

#### Etapa 5.5 — Reversão Temporal dos `extra_buses`, Portões `extra_bus_hop_gates` e Crédito Multi-Salto (`6813-6844`)
- **Processo aplicado:** Quando o ciclo atual possui um barramento extra (`eb_mod != None` e `prop_m != None`, como ocorre no ciclo 1 quando `num_macro_cycles = 2`):
  1. Remove a rotação relativística de tempo próprio do estado de entrada: `hf_b_in = apply_relativistic_proper_time_phase(hf_top, -prop_m, eb_mod.inv_freq)`.
  2. Mede o gradiente escalar do portão de mistura entre barramentos `extra_bus_hop_gates[hop_idx]`, atualiza `extra_bus_hop_gates[hop_idx]` em `[-0.5, 1.5]`, divide `gbus_here` entre a parcela que vai para `eb_mod` (`gbus_to_eb = g_hop_t * gbus_here`) e a parcela que retorna para o barramento anterior (`gbus = w_prev_t * gbus_here`).
  3. Chama `_credit_bus_joint_o1_(eb_mod, ...)` (detalhado nas Etapas 5.6 a 5.9).
  4. Remove a rotação `-prop_m` de `ghf`, soma `ghf_b` e `ghw_b`, e define `(hf_top, hw_top) = (hf_b_in, hw_b_in)` para o ciclo seguinte abaixo.
- **O que muda nos dados / bytes:** Atualiza o portão escalar `extra_bus_hop_gates[hop_idx]`, atualiza os parâmetros do `eb_mod` e desfaz o efeito de fase do barramento extra antes de voltar ao ciclo 0.
- **Por que esta etapa é necessária:** Em arquiteturas multi-salto (`M > 1`), cada barramento extra precisa receber crédito exato pela sua própria contribuição ao estado misturado `cur_bus` e ter sua rotação `SO(2)` removida antes de passar o sinal de erro adiante.

#### Etapa 5.6 — Crédito do Barramento — Pass A: `Tri-Compass` (`tri_compass_e8` e `tier_mix[3]`, `5549-5578`)
- **Processo aplicado:** Dentro de `_credit_bus_joint_o1_` (`harmonic_native_learning.py:5443-5951`), operando em fatias `b_tile` e acumuladores `StreamingE8Accum` (`< 4.5 MB`):
  1. Converte `grad_bus` através da derivada exata da saturação $x / \sqrt{1+\|x\|^2}$ via `_g_raw_bus_slice`, obtendo `g_raw_bus`.
  2. Reconstrói `tri_unit` (`Delta_local`, `P_perp_lang(Delta_origin)`, `P_perp_lang(Delta_goal)`) sem ter guardado cópias intermediárias.
  3. Avalia `tri_out`, acumula o gradiente do peso `tier_mix[3]` (`g_tm_sum[3]`) e atualiza `bus_mod.tri_compass_e8` com `dy_tri = (0.10 * tm[3]) * g_raw_bus`.
- **O que muda nos dados / bytes:** Atualiza `tri_compass_e8` (`E8 + Vernier`) e acumula a contribuição de `tier_mix[3]`.
- **Por que esta etapa é necessária:** Ensina a bússola semântica `Tri-Compass` a ponderar corretamente velocidade local, desvio da origem e direção ao objetivo sem manter ativações antigas em RAM.

#### Etapa 5.7 — Crédito do Barramento — Pass B / Estágio 2a-bis: Adjunto Reversível `Reverse Chunkwise WY` (`4739-4921`, `5683-5705`)
- **Processo aplicado:** Em `_reverse_chunkwise_wy_adjoint_into_dy_`:
  1. Usa **checkpointing em 2 níveis** (guarda na ida rápida apenas $\text{super\_cnt} = \lfloor\sqrt{N_{\text{chunks}}}\rfloor$ pontos de parada de `W_cur` com orçamento `<= 12 MB`, evitando guardar todos os estados `W_t` ao longo do tempo).
  2. Percorre cada super-bloco e cada bloco de trás para frente, inverte os vetores no tempo (`flip`) e resolve o sistema triangular inferior reverso:
     $$\left(I + b_{\text{rev}}\,\text{tril}(K_{\text{rev}}K_{\text{rev}}^T)\right) U_{\text{bwd,rev}} = b_{\text{rev}}\left(K_{\text{rev}} M_{\text{adj}}^T + \text{tril}(K_{\text{rev}}Q_{\text{rev}}^T) G_{\text{rev}}\right)$$
     onde `M_adj` é o **estado adjunto recorrente** (uma matriz do mesmo tamanho de `W_fast` que carrega, de trás para frente no tempo, o efeito acumulado dos erros futuros sobre as escritas passadas), atualizado a cada bloco por `M_adj += G^T Q - U_bwd^T K`.
  3. Extrai `(dv_c, db_c, dq_c, dk_c)`, passa pelas derivadas tangentes de `q`, `k_raw`, `k_ctx`, `v_unit` e `chan_gate` (com escalas `2^E` em cache), acumulando tudo em `dy_qkv`.
- **O que muda nos dados / bytes:** Preenche `dy_qkv [bt, T, 2*d_key + d_bus + G]` com o crédito exato da memória `W_fast` ao longo de todo o texto.
- **Por que esta etapa é necessária:** Sem o checkpointing em $\sqrt{N_{\text{chunks}}}$ e a inversão triangular reversa de `Chunkwise WY`, treinar associações de longo alcance exigiria guardar $\mathcal{O}(T)$ matrizes na memória (quebrando a invariância $\mathcal{O}(1)$).

#### Etapa 5.8 — Crédito do Barramento — Pass B / Estágio 2b: Roda Dupla Biortogonal (`BiorthogonalDualWheel`, `5708-5851`)
- **Processo aplicado:** Quando `biorth_slots > 0` e `seq_len >= 5`:
  1. Divide a sequência em `split_t = max(2, (2*T)//3)`: insere os top-`M` choques dos primeiros `2/3` (`1..split_t`) guardando a entrada pré-projeção `bpre_joint` de cada slot inserido.
  2. Avalia as consultas da cauda (`split_t..T`) com limpeza de Behrens–Scharf e chaves duais via Halley (`7` passos por bucket ou `8` no modo único).
  3. Atualiza os escalares `biorth_gain` e `biorth_kappa` diretamente.
  4. Calcula o crédito `(dv_slots, dk_slots)` e atualiza `qkv_e8` **diretamente nas posições históricas de escrita** (`bpre_joint`, taxa `0.65 * e8_lr`).
- **O que muda nos dados / bytes:** Ajusta `biorth_gain`, `biorth_kappa` e aplica um passo direcionado em `qkv_e8` sobre os eventos de choque que alimentaram a Roda Dupla.
- **Por que esta etapa é necessária:** Sem esse crédito direto em `bpre_joint`, os choques gravados no início do texto que só são lidos muito depois na cauda (`> 2/3` da sequência) nunca ensinariam `qkv_e8` a produzir melhores chaves e valores para recuperação a longa distância.

#### Etapa 5.9 — Crédito do Barramento — Pass B / Estágio 2c: Anel Deslizante, `.uscar`, `tier_mix` e `qkv_e8` (`5853-5951`)
- **Processo aplicado:**
  1. Reavalia em blocos de 256 tokens o Anel Deslizante (`ring_len`) para acumular as derivadas de `ring_kappa` e `tier_mix[1]`, avalia `W_fast` para `tier_mix[0]` e `uscar_store.query` para `tier_mix[2]`.
  2. Atualiza `bus_mod.ring_kappa` e `bus_mod.tier_mix[0..3]` (travados em `[0.05, 3.0]`).
  3. Executa `qkv_e8.accumulate_analytic_bwd(dy_qkv, joint_b)` e `_unit_rows_bwd_2e`, devolvendo `(g_hf_out, g_hw_out)`.
  4. Atualiza `bus_mod.qkv_e8` via `step_local_` (ou `StreamingE8Accum.apply_`) ponderado por `0.25 + 2.0 * surprise`.
- **O que muda nos dados / bytes:** Atualiza `ring_kappa`, `tier_mix`, `qkv_e8` e emite `(ghf_bus0, ghw_bus0)` de volta para a entrada do barramento.
- **Por que esta etapa é necessária:** Equilibra automaticamente a importância relativa das 5 camadas do `SCache` e fecha o circuito analítico de volta até a saída do fluxo perceptual.

#### Etapa 5.10 — Desrotação de Tempo Próprio (`-prop_t`) e Reversão/Atualização de `flow_percept` (`6857-6873`)
- **Processo aplicado:** No caminho central (`freeze_cut == 0`):
  1. Remove a rotação `SO(2)` de tempo próprio da discrepância `ghf` usando `-prop_t` e soma o crédito vindo do barramento: `ghf0 = apply_relativistic_proper_time_phase(ghf, -prop_t, eng.bus.inv_freq) + ghf_bus0`, `ghw0 = ghw + ghw_bus0`.
  2. Reverte os 2 passos de `eng.flow_percept.invert_and_local_credit(hf0, hw0, ghf0, ghw0, hf_raw, num_steps=2, step_mask=p_mask)` usando a mesma conjugação simplética de Halley da Etapa 5.3.
  3. Atualiza os parâmetros de `flow_percept` via `_apply_flow_updates_` e devolve `(ghf_raw = p_cred["ghf_in"] + p_cred["grad_bus"], ghw_raw = p_cred["ghw_in"])`.
- **O que muda nos dados / bytes:** Atualiza os geradores simpléticos `gen_form` e `gen_world` de `flow_percept` e coloca a discrepância no espaço bruto de saída do `ByteShockFrontEnd` (`ghf_raw, ghw_raw`).
- **Por que esta etapa é necessária:** Desfaz o acoplamento local entre forma e significado na entrada antes de creditar os polos individuais de cada byte.

#### Etapa 5.11 — Atualização Analítica `Tsallis-1.5` do Sensor Reflexo (`reflex_cap_poles` & `reflex_temp`, `6849-6852`, `6876-6882`)
- **Processo aplicado:** Recalcula `r_scores = r_temp_t * (hf_raw[:, :-1] @ unit(reflex_cap_poles).T)`, obtém as probabilidades esparsas `p_ref` via `tsallis15_spherical_cap_probs`, calcula `loss_reflex = mean(tsallis15_fenchel_young_loss(r_scores, next_ids))` e a discrepância exata `dr_mat = p_ref - y_oh`. Atualiza `eng.frontend.reflex_temp` em `[2.0, 24.0]` e atualiza `eng.frontend.reflex_cap_poles` via `pole_updaters[...].step_tangent_(g_rpoles, lr=self.pole_lr)`.
- **O que muda nos dados / bytes:** Refina os polos de previsão local `reflex_cap_poles` e a temperatura `reflex_temp` do sensor que gera `surprise`.
- **Por que esta etapa é necessária:** Faz o sensor de surpresa aprender continuamente quais transições de bytes se tornaram previsíveis (baixando `surprise` e liberando o caminho rápido `Gate G0`/`S1`) e quais continuam inesperadas.

#### Etapa 5.12 — Espalhamento Multi-Atraso (`wave_lags`) e Atualização dos Polos de Entrada e Pesos `ngram_weights` (`6884-6943`)
- **Processo aplicado:**
  1. Espalha (`index_add_`) `ghf_raw` e `ghw_raw` no `lag 0` e em cada atraso causal `lag` de `wave_lags` (`1, 2, 3, 5, 8, 13`) ponderado por `nw[idx_l + 1] / n_all` diretamente para os respectivos bytes de entrada (`ids[:, :-lag]`), formando `gf_poles` e `gw_poles`.
  2. Recalcula a superposição bruta `hf_acc_raw` e `hw_acc_raw`, aplica o recuo da normalização esférica (`ghf_acc`, `ghw_acc`) e computa o gradiente `g_nw` para cada peso de atraso, atualizando `eng.frontend.ngram_weights` em `[0.0, 2.5]` com piso `ngram_weights[0] >= 0.25`.
  3. Atualiza `eng.frontend.byte_form_poles` e `eng.frontend.byte_world_poles` via `pole_updaters[...].step_tangent_`.
- **O que muda nos dados / bytes:** No nosso probe, após 1 único passo `step_batch_`, `byte_form_poles` deslocou-se exatamente `0.109543` em norma euclidiana sobre a esfera unitária.
- **Por que esta etapa é necessária:** Fecha o circuito completo de volta até o byte bruto: os polos dos 256 bytes em `S_form` e `S_world` passam a refletir diretamente tudo o que o sensor local e as camadas profundas precisaram corrigir.

#### Etapa 5.13 — Núcleo `UVV` (1/5): Covariância `Block-64` ($2^E$) e Branqueamento Cúbico de Halley (`3705-3747`)
- **Processo aplicado:** Em `UnifiedVoronoiVernierE8Updater.step_local_batch_` (`harmonic_native_learning.py:3705-3747`), calcula as escalas exatas Sterbenz–Dekker $2^E$ de `x` e `dy` (`e_xf, e_dy`), acumula em blocos de 64 canais a **covariância de entrada** `batch_cov [n_blk, 64, 64]` ($X_b^T X_b / N$, que mede quais canais variam juntos ou têm amplitude maior), atualiza a média móvel `cov_blocks_bf16` (`(1 - alpha) * prev + alpha * batch_cov`) e calcula o **pré-condicionador de branqueamento** `prec_mats = _halley_spd_inv_direct(cov + eff_ridge * I, I, n_steps=8)` (8 passos da inversa cúbica de Halley 100% na GPU/MPS).
- **O que muda nos dados / bytes:** Atualiza `cov_blocks_bf16 [n_blk, 64, 64]` e produz as matrizes de branqueamento `prec_mats [n_blk, 64, 64]`.
- **Por que esta etapa é necessária:** Branquear o gradiente por `prec_mats` equaliza a curvatura de direções muito frequentes ou correlacionadas na entrada, acelerando dramaticamente a convergência sem guardar estados de otimizador por peso.

#### Etapa 5.14 — Núcleo `UVV` (2/5): Filtro `V1`, Reconstrução `on-the-fly` de `w_u` e Momento de Nesterov `INT4/INT8` (`3230-3282`, `3748-3754`)
- **Processo aplicado:**
  1. Se `cum_cov_blocks_bf16` existir (consolidação `V1` de domínios anteriores), calcula `null_mats = eps * _halley_spd_inv_direct(eps * I + cum_cov, I, n_steps=9)` para atenuar direções já ocupadas.
  2. Por fatia de linhas (`_compute_chunk_step_and_mom`), multiplica o gradiente `g_raw` por `prec_mats`, atualiza `row_act_ema_f16` e **reconstrói `w_u_c` na hora** (somando `lut_e8[codes_u8] + vor_u8_or_i8 * v_delta`, aplicando `FWHT-64` inversa e somando `bp_f16 @ ap_f16` e a cicatriz ternária).
  3. Desquantiza o momento `mom_q` (`INT4` ou `INT8`) com escalas `mom_sc_f16`, projeta o gradiente no plano tangente ($g_\perp$), atualiza o **momento de Nesterov** (`m_next = 0.88 * m + g_perp`, velocidade acumulada que amortece zigue-zagues e projeta à frente por `look_c = g_perp + 0.88 * m_next`) e reempacota `m_next` em `mom_q`.
- **O que muda nos dados / bytes:** Atualiza `row_act_ema_f16` e `mom_q / mom_sc_f16`, e gera o passo tangente pré-condicionado `look_c` sem nunca manter um tensor `[O, I]` residente de sombra `FP32`.
- **Por que esta etapa é necessária:** Permite usar momento de Nesterov e reconstrução exata do operador gastando apenas `4` ou `8 bits` de memória auxiliar por peso.

#### Etapa 5.15 — Núcleo `UVV` (3/5): Ortogonalização `Newton–Schulz` e Retração Exponencial (`3113-3158`, `3294-3299`)
- **Processo aplicado:** Em `_orthogonalize_chunk_tiles`:
  1. Aplica **5 iterações quínticas de Newton–Schulz** (`a=3.4445, b=-4.7750, c=2.0315`) sobre `look_cs` em fatias — um algoritmo feito só com multiplicações de matrizes que aproxima $M(M^T M)^{-1/2}$ sem SVD, equalizando os valores singulares para que todas as direções ortogonais aprendam no mesmo ritmo.
  2. Projeta no plano tangente de `w_u_c`.
  3. Se `null_mats` (`V1`) estiver ativo, multiplica em blocos de 64 (`u_step = null_mats @ u_unit`), atenuando qualquer atualização nas direções antigas na razão $\varepsilon / (\varepsilon + \lambda_{\text{passado}})$, e projeta novamente no plano tangente.
  4. Executa a **retração exponencial** na esfera `w_next_c = riemannian_exp_retract_2d(w_u_c, -lr * u_step)` e acumula `g_tau_c = (g_raw_c * w_next_c).sum()`.
- **O que muda nos dados / bytes:** Produz o deslocamento contínuo exato `delta_std_c = w_next_c - w_u_c` e a parcela de escala `g_tau_c`.
- **Por que esta etapa é necessária:** Mantém todas as linhas na esfera unitária e desvia novas atualizações para o subespaço nulo de tarefas anteriores (`V1`).

#### Etapa 5.16 — Núcleo `UVV` (4/5): Cicatriz Rápida `bp_f16 @ ap_f16`, Dither `Noble-8 Kronecker QMC`, `E_8` e Vernier (`2352-2458`, `3778-3940`)
- **Processo aplicado:**
  - **Caminho padrão (`fast_scar_rank == 0`, ex.: Fase 1 em `UVV(4, 0)`):** Rotaciona `delta_std_c` por `FWHT-64 * sqrt(I)` diretamente para `_commit_rot_delta_to_vernier_and_crystal_`.
  - **Caminho de marcha alta (`fast_scar_rank > 0`, ex.: `UVV(8, 16)` ativado na Etapa 6.5):** Quando não é passo de cura (`not do_heal`), projeta `delta_c` em uma sonda harmônica `b_probe` (`k_sub = min(2*r_p + 4, I, O)`), ortonormaliza com QR, calcula `top_r_svd` de rank `r_p` atualizando os fatores `FP16` `(b_new, a_new)` -> `(bp_f16, ap_f16)`, e envia **apenas o resíduo fora do subespaço rápido** (`tail_c = prev_c - b_new @ a_new`) para ser gravado no Vernier + `E_8` (`3834-3940`). Quando `do_heal=True`, incorpora `(b_old @ a_old) * frac_commit + delta_c` diretamente no Vernier + `E_8` e zera `bp_f16`.
  - **Dentro de `_commit_rot_delta_to_vernier_and_crystal_`:** Soma o **dither determinístico `Noble-8 Kronecker QMC`** (`_noble8_kronecker_dither_u01` — pequeno deslocamento determinístico baseado na razão áurea em 8D antes do `floor(d_rot / v_del + u_w)` para evitar arredondamento enviesado sempre para o mesmo lado), re-codifica cada bloco de 8 dimensões no ponto mais próximo do cristal `Gosset E_8` (`_assign_e8_chunk_fast`) e recentraliza `vor_u8_or_i8` sempre que um código `E_8` muda de célula de Voronoi.
- **O que muda nos dados / bytes:** Atualiza `codes_u8` (`1.000 bpw`), `vor_u8_or_i8` (`INT4`/`INT8`) e (quando `fast_scar_rank > 0`) `bp_f16`/`ap_f16`. No nosso probe inicial (`UVV(4,0)`), em `qkv_e8`, **`284` códigos `E_8` trocaram de célula** e **`3.715` bytes do Vernier foram atualizados**; após subir para `UVV(8,16)`, 1 passo ativou `bp_f16` com `amax = 0.058014`.
- **Por que esta etapa é necessária:** Evita travamento em fronteiras discretas graças ao sub-Voronoi Vernier + dither `Noble-8`, enquanto `bp_f16 @ ap_f16` absorve com alta fluidez os movimentos principais de posto baixo antes de consolidá-los no cristal.

#### Etapa 5.17 — Núcleo `UVV` (5/5): Atualização de `tau_base` / `gamma_scar` e Cura Periódica `ATLS` (`2659-2919`, `3302-3365`)
- **Processo aplicado:**
  1. `_update_tau_and_gamma_` atualiza a escala global do cristal `tau_base` (com proteção contra sela quando `|tau| < 0.05`) e, nos passos sem cura, atualiza a escala da cicatriz ternária `_gamma_scar_dev`.
  2. A cada `heal_every` passos (`do_heal = True`), `heal_ternary_scars_only_` (`2839-2918`) reconstrói o resíduo `w_u - w_q`, extrai os top-`scar_rank` componentes via SVD em subespaço (`_fit_ternary_scar_to_residual_fn_`), executa **2 iterações `ATLS` (Mínimos Quadrados Alternados Ternários)** — otimizando `B` ternário com `A` fixo e depois `A` ternário com `B` fixo via `quantize_ternary_pure` (`|w| > 0.68 * rms`) —, reempacota `a_tern_packed` e `b_tern_packed` em `2-bit` e reescreve `vor_u8_or_i8` com a sobra restante.
- **O que muda nos dados / bytes:** `tau_base` (no probe: `1.000002`), `_gamma_scar_dev`, `a_tern_packed`, `b_tern_packed` (`2-bit`) e `vor_u8_or_i8` são realinhados.
- **Por que esta etapa é necessária:** Mantém as cicatrizes ternárias `2-bit` continuamente ajustadas aos padrões estruturais mais fortes do resíduo do cristal, reduzindo a carga sobre o Vernier.

#### Etapa 5.18 — Atualização Geodésica de Polos 2D (`SphericalPoleGeodesicUpdater.step_tangent_`, `4032-4195`)
- **Processo aplicado:** Executada para cada matriz 2D de polos (`byte_form_poles`, `byte_world_poles`, `reflex_cap_poles`, `out_*_anchors`, `value_pole`, `scar_poles`, `scar_u`, `scar_v`, `domain_pole`):
  1. Projeta `raw_grad` no plano tangente sob escala Sterbenz–Dekker $2^E$ com expoente dinâmico `vel_exp` separado.
  2. Atualiza a velocidade tangente (`0.85 * v + g`) e forma o passo à frente `look`.
  3. Quando `d_cols % 64 == 0` e `r_rows >= 4`, estima a **curvatura `Fisher–Kalman` Block-64** (média móvel dos quadrados dos gradientes `g^T g`) e multiplica `look` pela inversa de Halley em 6 passos (`prec_mats`), adaptando o passo à curvatura local de cada direção.
  4. Quando `orthogonalize_ns=True` (`r_rows < 128`), aplica 5 passos de Newton–Schulz e retrai na esfera via `riemannian_exp_retract_2d`.
  5. Quando há `ortho_partner` (`scar_u` para `scar_v`), projeta fora o parceiro e normaliza duas vezes, mantendo **ortogonalidade de `Stiefel`** ($U \perp V$, isto é, vetores unitários e mutuamente perpendiculares em todo instante).
- **O que muda nos dados / bytes:** Todos os polos 2D permanecem sobre a esfera unitária (e `scar_u`/`scar_v` mutuamente ortogonais).
- **Por que esta etapa é necessária:** Garante geometria exata na esfera para tabelas de polos e geradores de Cayley sem deformar escalas nem colapsar pares `(U, V)`.

#### Etapa 5.19 — Subsistema Geométrico 3D (`ScarFieldPointFlow3D.learn_step_no_grad`, `point_scar_flow.py:618-852`)
- **Processo aplicado:** Invocado periodicamente durante o treino (`colab_train_4h_heavy_v11_2.py:1268, 1382`):
  1. Parte de uma **esfera de Fibonacci 3D** determinística `x_0_4d` (`build_canonical_fibonacci_sphere` — distribui pontos quase uniformemente sobre a esfera 3D usando o ângulo áureo $\pi(3-\sqrt{5})$, como sementes em um girassol) e pareia com a nuvem alvo `x_1_target` usando **Transporte Ótimo de Chamfer** (`_pair_chamfer_ot_chunked` — cada ponto inicial casa com o ponto mais próximo no alvo dentro de orçamento `<= 4 MB`).
  2. Escolhe um **tempo determinístico de Halton** `tau` em `[0.02, 0.98]` (sequência determinística de baixa discrepância baseada em inversão de dígitos primos que cobre o intervalo sem aleatoriedade), forma o ponto interpolado `x_tau = (1 - tau)*x_0 + tau*x_1` e a velocidade alvo exata `v_star = x_1 - x_0`.
  3. Roda `forward_velocity(x_tau, z_world, tau, return_cache=True)` (`E8SphericalLinear`, `K_geo` passos reversíveis de Cayley–Woodbury e ponderação `Tsallis-1.5`), mede `dv = v_pred - v_star` e propaga analiticamente em `@torch.no_grad()` atualizando operadores `E8` e polos 3D.
- **O que muda nos dados / bytes:** No nosso probe com 32 pontos 3D acoplados a `hw_cur`, retornou:
  - `loss_ot = 0.029042` (erro médio quadrático de transporte entre velocidade prevista e velocidade alvo);
  - `vel_cos = 0.252846` (cosseno médio entre direção prevista e direção alvo de movimento);
  - `point_rms = 1.075603` (escala RMS dos pontos reconstruídos na nuvem 3D);
  - `cap_sparsity = 0.238281` (fração de polos condicionantes com peso ativo `> 0` na calota `Tsallis-1.5`).
- **Por que esta etapa é necessária:** Acopla diretamente o espaço conceitual `S_world` da linguagem à síntese geométrica 3D determinística sob as mesmas leis (`E8` + `Cayley` + `Tsallis-1.5` + `@torch.no_grad()`).

---

### Fase 6 — Consolidação Contínua, Calibração, Sono `.uscar`, Marcha Elástica, Recozimento e Exportação

#### Etapa 6.1 — Consolidação Contínua `V1` (`consolidate_continual_domain_`, `3944-3980`, `7160-7166`)
- **Processo aplicado:** Em `harmonic_native_learning.py:7160-7166` e `3944-3980` (`colab_train_4h_heavy_v11_2.py:1156`), percorre cada `UnifiedVoronoiVernierE8Updater`, normaliza os blocos de covariância `cov_blocks_bf16` cujo **traço médio** (média dos elementos da diagonal do bloco `64x64`) excede `2.0`, acumula em `cum_cov_blocks_bf16` (também limitado a traço médio `<= 2.0`) e zera o acumulador de momento (`mom_q`, `mom_sc_f16`).
- **O que muda nos dados / bytes:** Grava na memória persistente de cada camada quais direções de entrada `64x64` foram fortemente ativadas no domínio que acabou de terminar (`18` operadores consolidados no probe), mantendo `0.0%` de pesos congelados.
- **Por que esta etapa é necessária:** Nas fases seguintes, o filtro `null_mats = eps * (eps*I + G_past)^(-1)` desvia novas atualizações para o **subespaço nulo** das tarefas antigas (as direções livres ortogonais à memória anterior), evitando esquecimento catastrófico.

#### Etapa 6.2 — Calibração `GoldenSlice` (`calibrate_golden_slice_nullspace_`, `6987-7012`)
- **Processo aplicado:** Em `colab_train_4h_heavy_v11_2.py:1157` -> `harmonic_native_learning.py:6987-7012`, passa frases paralelas multilíngues (`PARALLEL_CALIBRATION_QUADS`, `[C, L, T]`) por `forward_sequence`, extrai resíduos centrados por conceito (`h - mean_lang(h)`), aplica SVD (`_mps_safe_svd` em `ProcrustesLanguageNullspace`) e instala os top `k_lang` vetores superficiais de idioma em `golden_u_lang` (`[d_world, k_lang]`) de todos os barramentos.
- **O que muda nos dados / bytes:** No nosso probe, preencheu `golden_u_lang [64, 8]` nos `2` barramentos (`eng.bus` e `extra_buses[0]`).
- **Por que esta etapa é necessária:** Permite que o `Tri-Compass` (Etapa 2.7) subtraia variações puramente linguísticas/superficiais via `P_perp_lang`, expondo o conteúdo semântico universal.

#### Etapa 6.3 — Calibração do Projetor Oblíquo de Behrens–Scharf (`calibrate_behrens_scharf_from_batch_`, `7015-7081`)
- **Processo aplicado:** Em `colab_train_4h_heavy_v11_2.py:1159` -> `harmonic_native_learning.py:7015-7081`, passa um lote misto (`cb_x`, `cb_ooc`, `cb_m`) para coletar chaves `k_ctx`: as de alta surpresa dentro do cone formam a base do sinal útil (`U_S`), e as de `out_of_cone_mask` formam a base da interferência correlacionada (`jammer`). Ajusta `BiorthogonalObliqueProjector` (`scar_codec/core.py`) e instala nos barramentos.
- **O que muda nos dados / bytes:** Instala o projetor oblíquo `_oblique_projector` nos `2` barramentos (`eng.bus` e `extra_buses[0]`).
- **Por que esta etapa é necessária:** Permite à Roda Dupla Biortogonal (Etapa 2.4) anular interferências correlacionadas (`jammers`) de modo oblíquo sem apagar o sinal útil mesmo quando ambos não são perpendiculares.

#### Etapa 6.4 — Consolidação de Sono e Cunhagem `.uscar` (`sleep_consolidate_and_mint_uscar_`, `7084-7157`)
- **Processo aplicado:** Em `colab_train_4h_heavy_v11_2.py:1160` -> `harmonic_native_learning.py:7084-7157` e `proper_time_bus.py:630-723`:
  Para cada domínio (`prose`, `reasoning`, etc.), executa `forward_sequence`, seleciona os top-256 pares `(h_world, bus_ctx)` e chama `mint_zero_sgd_rrr`: resolve **Regressão de Posto Reduzido com Ridge (`RRR`)** em forma fechada — $(Q^T Q + \lambda I)^{-1} Q^T Y$ (ou forma dual de Woodbury $Q^T(Q Q^T + \lambda I_N)^{-1} Y$ quando $N < d_{\text{world}}$), onde $\lambda I$ estabiliza a inversão matricial (*Ridge*) — e depois fatora por SVD mantendo apenas os `rank` componentes principais ("posto reduzido": `(a_proj, b_value)`) em torno do polo médio `pole_world`, armazenando um `UScarPoleCartridge`. Opcionalmente alinha o `domain_pole` do especialista `MoS` correspondente (`0.85 * cur + 0.15 * tgt`), aproxima seus 6 planos ao ternário e chama `consolidate_continual_domain_(0.05)`.
- **O que muda nos dados / bytes:** No probe, cunhou `2` cartuchos (`sleep_prose` e `sleep_reasoning`) no `uscar_store` e consolidou `18` operadores.
- **Por que esta etapa é necessária:** Transfere conhecimento rápido e contextual do barramento para cartuchos permanentes e modulares sem precisar treinar pesos centrais por múltiplas épocas adicionais.

#### Etapa 6.5 — Comutação Elástica de Marcha `UVV(4, 0) -> UVV(8, 16)` e Caminho Vivo `(bp_f16, ap_f16)` (`set_plasticity_gear_`)
- **Processo aplicado:** Em `scripts/colab_train_4h_heavy_v11_2.py:1165`, antes da fase principal Foundation/MoS, o treinador executa `trainer.set_plasticity_gear_(vernier_bits=8, fast_scar_rank=16)` (`harmonic_native_learning.py:5205-5212` -> `2574-2656`). Em cada um dos 18 `UnifiedVoronoiVernierE8Updater`:
  1. Converte o acumulador fino `vor_u8_or_i8` de **nibbles de 4 bits** (`delta = 1.20 / 7.5 = 0.16`, alcance `[-8..+7]`) para **`int8` de 8 bits** (`delta = 1.28 / 127.0 = 0.010079`, alcance `[-127..+127]`, `0.0` corte na troca `4 -> 8`!) multiplicando por `old_del / new_del`, e promove `mom_q` de `INT4` para `INT8` preservando o momento acumulado.
  2. Aloca o par de **cicatriz rápida de posto 16** em `FP16`: `bp_f16 [O, 16]` zerado inicialmente (`_fast_ba_known_zero = True`) e `ap_f16 [16, I]` inicializado com quadro harmônico unitário (`build_harmonic_unit_frame`), anexando `_fast_plasticity_ba = (bp_f16, ap_f16)` à camada.
  3. Enquanto `fast_scar_rank = 16` estiver ativo, tanto `_forward_subvoronoi_impl` (`1877-1882`) quanto `_accumulate_analytic_bwd_impl` (`1997-2002`) somam diretamente `tau_s * ((x_r_s @ ap_f.T) @ bp_f.T)` sem passagem extra por `FWHT-64`, e `step_local_batch_` (`3834-3941`) absorve os ganhos principais de posto `16` em `(bp_f16, ap_f16)`, jogando apenas a sobra fora desse subespaço no Vernier de 8 bits + cristal `E_8`.
- **O que muda nos dados / bytes:** No nosso probe (`qkv_e8`, `O=196, I=128`), `vor_u8_or_i8` passa de `(196, 64) uint8` para `(196, 128) int8` com passo `15.87x` mais fino (`0.010079`), nascem `bp_f16 (196, 16)` e `ap_f16 (16, 128)` em `float16`, e após 1 único passo `step_batch_` nessa marcha `bp_f16` já absorve `amax = 0.058014` do ajuste de posto 16!
- **Por que esta etapa é necessária:** O pré-treino inicial em `UVV(4, 0)` é ultracompacto; ao subir para a fase principal Foundation/MoS, a marcha elástica `UVV(8, 16)` multiplica por ~16 a resolução sub-Voronoi e abre uma via rápida de posto 16 em `FP16` sem perder nada do estado já cristalizado.

#### Etapa 6.6 — Recozimento Progressivo para Cristal Puro (`anneal_to_crystal_only_` / `anneal_progressive_to_crystal_`, `5215-5400`)
- **Processo aplicado:** Em `harmonic_native_learning.py:5215-5400` e `2921-3110`, `flush_vernier_to_crystal_` incorpora todo o resíduo acumulado em `vor_u8_or_i8` e em `bp_f16 @ ap_f16` diretamente nos códigos `Gosset E_8` (`_assign_e8_chunk_fast`) e nas cicatrizes ternárias `2-bit` (via `ATLS`), zera o Vernier (`0x88` / `0`), retorna à marcha base `(vernier_bits=4, fast_scar_rank=0)` e alterna `forward_mode = "crystal_only"`.
- **O que muda nos dados / bytes:** Todos os `18` atualizadores no probe passaram a rodar exclusivamente sobre o cristal `1.000 bpw` + cicatrizes `2-bit` (`vor_u8_or_i8` zerado em `0x88`).
- **Por que esta etapa é necessária:** Garante **desvio numérico zero (`0.0` drift)** entre o comportamento do modelo ao final do treinamento e o formato ultracompacto salvo em disco.

#### Etapa 6.7 — Serialização Sem `pickle` com `CRC32` e Carregamento `mmap` (`.sfield.scar`, `3108-3390`)
- **Processo aplicado:** `ScarFieldEngine.save_packed_scar_container` (`engine.py:3108-3221` -> `scar_codec/binary_format.py:641-689`) empacota todos os tensores `e8::*` (`codes_u8`, `a_tern`, `b_tern`, `scalars`, `shape`), polos `pole::*`, buffers `buf::*` (`inv_freq`, `golden_u_lang`, `world_jammer_basis`), especialistas `MoS`, cartuchos `.uscar` e projetores `oblique::*` em um arquivo binário alinhado a 64 bytes **sem `pickle`** (*Zero-Pickle*, evitando qualquer risco de execução de código ao abrir o arquivo), protegido por soma de verificação **`CRC32`** sobre cabeçalho, manifesto JSON e carga útil. Na leitura, `load_packed_scar_mmap` (`engine.py:3225-3390`) mapeia os arrays diretamente do disco via **`mmap`** do sistema operacional (sem copiar tudo para RAM de uma vez).
- **O que muda nos dados / bytes:** No probe, gerou o arquivo `probe.sfield.scar` de **`641.792 bytes`**. Ao recarregá-lo com `verify_crc=True` e re-executar `forward_sequence`, a similaridade cosseno entre os estados `h_world` antes e depois de salvar foi exatamente **`1.0`** (`mmap_world_cos = 1.0`).
- **Por que esta etapa é necessária:** Garante integridade contra corrupção silenciosa (`CRC32`), segurança sem execução de código (`Zero-Pickle`) e carregamento instantâneo do disco para memória (`mmap`).

---

### Nota Técnica: Wrappers Multi-Trabalhador e Ramos de Fallback

1. **Wrappers Multi-Trabalhador (`MacroScoutGeodesicFleet`, `SharedCrystalMacroSwarm`, `BatchedScarFieldSuperEngine`):** Em pipelines multi-trabalhador (`scar_field/macro_scout_fleet.py` e `scar_field/batched_super_fleet.py`), `M` trabalhadores rodam rodadas concorrentes de `tr.step_batch_` (ou passo vetorizado `[M, B, T]`), realinham seus fatores permutáveis por transporte ótimo (**`Sinkhorn`** via `project_sinkhorn_bijection` de `scar_cache/sinkhorn_rebasin.py` — algoritmo que equilibra repetidamente linhas e colunas até formar um pareamento suave um-para-um entre unidades equivalentes de trabalhadores distintos) e combinam suas atualizações tangentes usando a mesma função `biorthogonal_conflict_free_tangent_merge`.
2. **Ramos de Fallback Claramente Identificados no Código:**
   - **`BipartiteSphericalCapMixer` (`scar_field/multihop_v10.py:38-124`):** Usado **somente** se `cfg.enable_reversible_harmonic_mixer == False` e `cfg.enable_spherical_cap_mixer == True` (`engine.py:434-446`). Por não ser algebricamente reversível, obriga `step_batch_` (`6317-6320, 6709-6762`) a guardar `(hf_fm, hw_fm)` como par legado. Todos os pipelines ativos `v11.2` usam `enable_reversible_harmonic_mixer=True` (`ReversibleBlockCayleyHarmonicMixer`).
   - **`Block64KalmanE8Updater` (`harmonic_native_learning.py:640-1129`):** Fallback usado **somente** se `use_unified_voronoi_vernier=False` ou em camadas com `_shared_crystal_source is not None` (`5104-5124`); diferente do `UnifiedVoronoiVernierE8Updater`, ele mantém uma matriz `weight_sphere FP32` durante o treino.
   - **`vac_bus_arbitration="legacy_max"` (`byte_shock_simplex.py:1363-1368`):** Fallback simples `max(cos_w_max, cos_b_max)` sem o portão cúbico de coerência de mundo (`"world_gated"`).

---

## 4. Caminhada Concreta Passo a Passo com Bytes Reais (Medida em Execução Real)

Abaixo está o rastro completo medido diretamente pela execução real (somente leitura) de `ScarFieldEngine` + `initialize_tabula_rasa_v10_spectral_` + `ScarFieldHarmonicNativeTrainer.step_batch_` (`d=64, G=4, num_macro_cycles=2, s2_steps=2, wy_chunk_size=16, biorth_slots=16, scout_g0_theta=0.18, shock_closure_decay=0.80, f2_coalesce_theta=0.32`) sobre a sequência de 27 bytes:

`b"\x02User: 2+2?\n\x03Assistant: 4\x04\n"`

e sobre a janela OOC de controle `b"\x02User: Zqxwvkjhgf?\n\x03\x00"` (preenchida à direita até `T = 32` com `0x20`).

### 4.1 Estado Concreto Inicial em `T = 0` (Antes da Entrada do 1º Byte)

Antes que `t = 0` (`0x02`) entre no motor, o estado concreto já inicializado e cristalizado na memória é:
- **Operador `eng.bus.qkv_e8` (`[196, 128]`, cristalizado Zero-Sombra):**
  - `weight_sphere = None` (deletado);
  - Primeiros 8 códigos `Gosset E_8` da linha 0 (`codes_u8[0, :8]`): `[175, 166, 161, 210, 102, 18, 121, 71]`;
  - Primeiros 8 bytes do Vernier `INT4` da linha 0 (`vor_u8_or_i8[0, :8]`): `['0x97', '0x9a', '0x52', '0x8c', '0x67', '0xb6', '0xa4', '0xaa']`;
  - Escalas: `tau_base = 1.0`, `gamma_scar = 0.370256`.
- **Polos iniciais semeados em `T = 0` (`ByteShockFrontEnd`, após SVD do PPMI-1.5):**
  - `byte_form_poles[0x02, :4]` = `[-0.3153, -0.2423, -0.0279, -0.0036]`;
  - `byte_form_poles[0x55, :4]` (`'U'`) = `[-0.1072, -0.2653, -0.3669, -0.2002]`;
  - `byte_world_poles[0x34, :4]` (`'4'`) = `[-0.0360, -0.0609, 0.0671, 0.1170]`.
- **Memória `SCache` (`KalmanBusState` para `B = 2`):**
  - `norma(w_fast) = 0.0` (vazia), `proper_time = 0.0`, `ring_valid = False`, `biorth_valid = False`;
  - Tamanho total alocado: **`88.038 bytes`** em `eng.bus.init_state(2)` (**`176.076 bytes`** no motor completo com `extra_states`).

### 4.2 Tabela Completa de Transformação Byte a Byte (`t = 0..26`, sem omissões)

| `t` | Byte (`hex` / char) | Surpresa $s_t$ | Quebra `F2` | Relógio `prop_t` | Porta `beta` (média) | Surpresa Efetiva (`eff_s`) | Máscara `step_mask` (`S1/S2`) | Máscara `extra_mask` (`G0/S1/S2`) | Norma `\|bus_ctx\|` | Suporte `max_w_cos` | Juiz $V(h_w)$ | Próximo Byte Real (`p_next`) | Bytes Ativos na Calota (`act_V`) | Perda `Tsallis-1.5` (`fy`) |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :--- | :--- | :-: | :-: | :-: | :--- | :-: | :-: |
| `0` | `0x02` (`STX`) | `1.0000` | `1` | `1.0000` | `0.6479` | `1.0000` | `[1.0, 1.0]` (`S2`) | `[1.0, 1.0]` (`S2`) | `0.0072` | `0.9978` | `+0.1081` | `0x55` `'U'` (`0.4034`) | `4` | `0.5030` |
| `1` | `0x55` (`'U'`) | `0.0000` | `0` | `1.0200` | `0.0000` | `0.0000` | `[2.0, 0.0]` (`S1`) | `[0.0, 0.0]` (`G0`) | `0.0677` | `0.9398` | `+0.0555` | `0x73` `'s'` (`0.0000`) | `55` | `2.3845` |
| `2` | `0x73` (`'s'`) | `0.0153` | `0` | `1.0550` | `0.0000` | `0.0153` | `[2.0, 0.0]` (`S1`) | `[0.0, 0.0]` (`G0`) | `0.0063` | `0.7415` | `-0.0401` | `0x65` `'e'` (`0.2455`) | `53` | `0.7280` |
| `3` | `0x65` (`'e'`) | `0.3571` | `1` | `1.4249` | `0.0000` | `0.4501` | `[1.0, 1.0]` (`S2*`) | `[1.0, 1.0]` (`S2*`) | `0.0063` | `0.8040` | `+0.2119` | `0x72` `'r'` (`0.0000`) | `45` | `1.6557` |
| `4` | `0x72` (`'r'`) | `0.2856` | `0` | `1.7249` | `0.0000` | `0.4501` | `[1.0, 1.0]` (`S2*`) | `[1.0, 1.0]` (`S2*`) | `0.0065` | `0.6512` | `-0.0308` | `0x3a` `':'` (`0.0148`) | `72` | `1.3240` |
| `5` | `0x3a` (`':'`) | `0.1453` | `0` | `1.8872` | `0.0000` | `0.1453` | `[2.0, 0.0]` (`S1`) | `[0.0, 0.0]` (`G0`) | `0.0065` | `0.8670` | `+0.1330` | `0x20` `' '` (`0.0000`) | `23` | `1.9522` |
| `6` | `0x20` (`' '`) | `0.1162` | `0` | `2.0211` | `0.0000` | `0.1162` | `[2.0, 0.0]` (`S1`) | `[0.0, 0.0]` (`G0`) | `0.0072` | `0.7815` | `+0.0694` | `0x32` `'2'` (`0.0000`) | `124` | `2.4477` |
| `7` | `0x32` (`'2'`) | `1.0000` | `1` | `3.0211` | `0.6830` | `1.0000` | `[1.0, 1.0]` (`S2`) | `[1.0, 1.0]` (`S2`) | `0.0066` | `0.8998` | `-0.0554` | `0x2b` `'+'` (`0.0000`) | `24` | `2.1894` |
| `8` | `0x2b` (`'+'`) | `0.8000` | `1` | `3.8251` | `0.3431` | `0.8000` | `[1.0, 1.0]` (`S2`) | `[1.0, 1.0]` (`S2`) | `0.0680` | `0.9028` | `+0.0687` | `0x32` `'2'` (`0.0073`) | `32` | `1.6498` |
| `9` | `0x32` (`'2'`) | `0.3070` | `0` | `4.1460` | `0.0000` | `0.3070` | `[2.0, 0.0]` (`S1`) | `[2.0, 0.0]` (`S1`) | `0.1283` | `0.8545` | `-0.0569` | `0x3f` `'?'` (`0.0000`) | `17` | `1.9534` |
| `10` | `0x3f` (`'?'`) | `0.9997` | `1` | `5.1457` | `0.6632` | `0.9997` | `[1.0, 1.0]` (`S2`) | `[1.0, 1.0]` (`S2`) | `0.0420` | `0.8525` | `+0.1793` | `0x0a` `'\n'` (`0.0000`) | `16` | `2.1964` |
| `11` | `0x0a` (`'\n'`) | `0.7998` | `1` | `5.9495` | `0.3594` | `0.7998` | `[1.0, 1.0]` (`S2`) | `[1.0, 1.0]` (`S2`) | `0.0708` | `0.9125` | `-0.1501` | `0x03` (`ETX`) (`0.0000`) | `55` | `2.5498` |
| `12` | `0x03` (`ETX`) | `0.8200` | `1` | `6.7731` | `0.3738` | `0.8200` | `[1.0, 1.0]` (`S2`) | `[1.0, 1.0]` (`S2`) | `0.0985` | `0.8659` | `+0.0740` | `0x41` `'A'` (`0.0004`) | `22` | `1.5825` |
| `13` | `0x41` (`'A'`) | `0.4590` | `1` | `7.2429` | `0.0000` | `0.4590` | `[1.0, 1.0]` (`S2`) | `[1.0, 1.0]` (`S2`) | `0.0509` | `0.8599` | `-0.0192` | `0x73` `'s'` (`0.2291`) | `8` | `0.7809` |
| `14` | `0x73` (`'s'`) | `0.3672` | `1` | `7.6227` | `0.0000` | `0.3672` | `[2.0, 0.0]` (`S1`) | `[2.0, 0.0]` (`S1`) | `0.0550` | `0.7501` | `-0.1791` | `0x73` `'s'` (`0.8618`) | `7` | `0.0337` |
| `15` | `0x73` (`'s'`) | `0.8009` | `1` | `8.4277` | `0.3384` | `0.8009` | `[1.0, 1.0]` (`S2`) | `[1.0, 1.0]` (`S2`) | `0.1000` | `0.7597` | `-0.0147` | `0x69` `'i'` (`0.0004`) | `9` | `1.7873` |
| `16` | `0x69` (`'i'`) | `0.6408` | `1` | `9.0756` | `0.0946` | `0.6408` | `[1.0, 1.0]` (`S2`) | `[1.0, 1.0]` (`S2`) | `0.1366` | `0.7708` | `-0.1147` | `0x73` `'s'` (`0.0032`) | `108` | `1.4737` |
| `17` | `0x73` (`'s'`) | `0.6019` | `1` | `9.6854` | `0.0511` | `0.6019` | `[1.0, 1.0]` (`S2`) | `[1.0, 1.0]` (`S2`) | `0.2271` | `0.8311` | `-0.0339` | `0x74` `'t'` (`0.0366`) | `6` | `1.5194` |
| `18` | `0x74` (`'t'`) | `0.9926` | `1` | `10.6782` | `0.6298` | `0.9926` | `[1.0, 1.0]` (`S2`) | `[1.0, 1.0]` (`S2`) | `0.1063` | `0.7544` | `+0.0660` | `0x61` `'a'` (`0.0000`) | `51` | `2.1510` |
| `19` | `0x61` (`'a'`) | `0.8617` | `1` | `11.5427` | `0.4440` | `0.8617` | `[1.0, 1.0]` (`S2`) | `[1.0, 1.0]` (`S2`) | `0.1771` | `0.7975` | `+0.0245` | `0x6e` `'n'` (`0.0953`) | `10` | `1.0507` |
| `20` | `0x6e` (`'n'`) | `0.6894` | `1` | `12.2383` | `0.1655` | `0.6894` | `[1.0, 1.0]` (`S2`) | `[1.0, 1.0]` (`S2`) | `0.0980` | `0.7053` | `+0.0865` | `0x74` `'t'` (`0.2551`) | `58` | `0.5590` |
| `21` | `0x74` (`'t'`) | `0.4234` | `1` | `12.6732` | `0.0000` | `0.4234` | `[2.0, 0.0]` (`S1`) | `[2.0, 0.0]` (`S1`) | `0.1215` | `0.6889` | `+0.0171` | `0x3a` `':'` (`0.0000`) | `19` | `1.7350` |
| `22` | `0x3a` (`':'`) | `1.0000` | `1` | `13.6732` | `0.6304` | `1.0000` | `[1.0, 1.0]` (`S2`) | `[1.0, 1.0]` (`S2`) | `0.0873` | `0.8468` | `+0.1113` | `0x20` `' '` (`0.0000`) | `14` | `1.9201` |
| `23` | `0x20` (`' '`) | `0.8000` | `1` | `14.4772` | `0.3329` | `0.8000` | `[1.0, 1.0]` (`S2`) | `[1.0, 1.0]` (`S2`) | `0.3689` | `0.8910` | `+0.1242` | `0x34` `'4'` (`0.0163`) | `71` | `1.3570` |
| `24` | `0x34` (`'4'`) | `0.7839` | `1` | `15.2654` | `0.3210` | `0.7839` | `[1.0, 1.0]` (`S2`) | `[1.0, 1.0]` (`S2`) | `0.1063` | `0.9105` | `-0.0938` | `0x04` (`EOT`) (`0.2204`) | `16` | `0.7207` |
| `25` | `0x04` (`EOT`) | `0.8200` | `1` | `16.0890` | `0.3873` | `0.8200` | `[1.0, 1.0]` (`S2`) | `[1.0, 1.0]` (`S2`) | `0.1234` | `0.8726` | `-0.0101` | `0x0a` `'\n'` (`0.2494`) | `16` | `0.6086` |
| `26` | `0x0a` (`'\n'`) | `0.0194` | `0` | `16.1280` | `0.0000` | `0.4501` | `[1.0, 1.0]` (`S2*`) | `[1.0, 1.0]` (`S2*`) | `0.2645` | `0.8754` | `-0.1022` | — | — | — |

> *Observação:* Nas linhas marcadas com `S2*` (`t=3, 4, 26`), a surpresa local estava abaixo de `0.45`, mas o **escalonamento pós-barramento** detectou margem epistêmica `p1 - p2 < 0.22` e promoveu automaticamente o byte para `S2` (`eff_s = 0.4501`).

### 4.3 Medições Reais de Invariância $\mathcal{O}(1)$, Discrepância, Marcha Elástica, Atualização e Exportação

1. **Invariância Estrita $\mathcal{O}(1)$ do `SCache` (`delta_bytes = 0`):**
   - Tamanho completo de `KalmanBusState` (`eng.bus.init_state(2).total_state_bytes`) antes de rodar `T = 32`: **`88.038 bytes`** (`71.496 bytes` dos 16 tensores principais + `16.542 bytes` dos 7 buffers auxiliares `biorth_pend_*`, `origin_*` e `f2_patch_age`); no motor completo com `extra_states` (`eng.init_state(2)` para `num_macro_cycles=2, enable_multihop_buses=True`), **`176.076 bytes`**.
   - Tamanho após `T = 32`: **`88.038 bytes`** (`eng.bus`) / **`176.076 bytes`** (motor), com `norma(w_fast) = 2.5580`.
   - Tamanho após `T = 128`: **`88.038 bytes`** (`eng.bus`) / **`176.076 bytes`** (motor) — **`delta_bytes = 0` exatos**.
2. **Discrepância de Saída `d_scores` (com `target_loss_mask` ativo nos bytes reais):**
   - Usando `target_loss_mask` = `1.0` nos bytes reais (`t=0..25` da linha 0 e `t=0..19` da linha 1) e `0.0` no preenchimento `0x20` à direita (`t >= 27` / `t >= 21`):
     - Em `t=0` (previsão de `'U'` com `p=0.4034` e `surprise[0, 1] = 0.0`): norma L2 de `d_scores[0, 0]` = **`0.4592`**.
     - Em `t=24` (`'4'`, prevendo o próximo byte `0x04` `EOT`): ponderado pela surpresa do próximo byte **`surprise[0, 25] = 0.8200`** via `surp_w = 1 + 3 * surprise[:, 1:]`, norma L2 de `d_scores[0, 24]` = **`1.8013`**.
3. **Caso OOC e Abstenção Física `0x00`:**
   - Na linha 1 (`b"\x02User: Zqxwvkjhgf?\n\x03\x00"`), no índice `t=20` (`0x00`), o suporte `max_w_cos` caiu para **`0.2362`**, abaixo do limiar de vácuo `eff_vac_kappa = 0.265625` (enquanto os bytes anteriores estavam em `0.8663..0.8714`).
   - Em modo interativo (`step_byte_interactive(..., require_world_support=True)`), quando `max_world_cosine < eff_vac_kappa`, o motor retornou `action_byte = 0` (`0x00`) e `is_vacuum_abstain = True`. No caso dentro do cone, retornou `action_byte = 10` (`'\n'`), `active_cap_size = 29`, `margin = 0.0158 < 0.22`, acionando **`ghost_jump_used = True`**.
4. **Mudanças Físicas Reais Após 1 Único Passo `step_batch_` (com `target_loss_mask` não-preenchimento):**
   - Métricas do passo: `loss = 2.482825`, `loss_cap = 1.647759`, `loss_reflex = 1.236997`, `loss_ghost_jump = 0.728612`, `loss_judge = 0.685066`, `loss_vacuum = 0.367153`, `loss_in_cone = 0.265904`.
   - Mudanças nos tensores discretos de `eng.bus.qkv_e8`: **`284` códigos `Gosset E_8` mudaram de célula**, **`3.715` bytes do Vernier `INT4` mudaram**, `tau_base = 1.000002`, e a norma de variação em `byte_form_poles` foi **`0.109543`**.
   - Passo seguinte com `MoSGeodesicDomainBank(top_k=2)` montado: `loss_cap` caiu de `1.647759` para **`1.396407`**.
5. **Marcha Elástica `set_plasticity_gear_(vernier_bits=8, fast_scar_rank=16)`:**
   - Promoveu todos os `18` operadores `UVV`: em `qkv_e8`, `vor_u8_or_i8` mudou para `(196, 128) int8` com passo `0.010079`, e alocou `bp_f16 (196, 16)` + `ap_f16 (16, 128)` em `float16`; após 1 passo `step_batch_`, `bp_f16` já registrou `amax = 0.058014` (`loss_cap = 1.64779`).
6. **Consolidação, 3D, Sono `.uscar`, Recozimento e Exportação `.sfield.scar`:**
   - `PointScarFlow3D.learn_step_no_grad` (32 pontos Fibonacci $S^2$): `loss_ot = 0.029042`, `vel_cos = 0.252846`, `point_rms = 1.075603`, `cap_sparsity = 0.238281`.
   - `GoldenSlice`: `u_lang` `[64, 8]`; `Behrens-Scharf`: `2` barramentos calibrados; `Sleep`: `2` cartuchos `.uscar` cunhados + `18` operadores consolidados em `V1`; `Recozimento`: `18` atualizadores fechados em `crystal_only` (`vor_u8_or_i8 = 0x88`).
   - Arquivo `probe.sfield.scar`: **`641.792 bytes`**, recarregado via `mmap` com `verify_crc=True` e similaridade cosseno exata **`1.0`** frente ao motor original.
