# Roadmap — **ScarWorld**: Engine 3D *Neural-Native* Procedural para Criação por Agentes de IA (Sem Estúdio 3D)

> **Tese Central:** Eliminar a dependência de estúdios de 100–300 artistas substituindo malhas estáticas, UV mapping, diálogos pré-escritos e pacotes de 150 GB por uma **engine 100% nativa (`C11/C++20 + Metal/Vulkan/CUDA`) orientada a campos contínuos, geometria neural em tempo real, memória episódica $\mathcal{O}(1)$ persistente e um loop fechado de autoria por agentes de IA ("A Forja")**.
>
> **Calibração de Prazo:** Estimativas baseadas na **nossa velocidade real medida** (`42` dias para construir toda a stack nativa `native/` com revisão tri-papel `3/3` e CI verde) — separando estritamente **tempo de engenharia** de **tempo de GPU/mercado**.

---

## 1. Arquitetura do Sistema (Sem Ponto Único de Falha)

```mermaid
flowchart TD
    subgraph FORGE["Camada 4 — A Forja (Autoria por Agentes de IA, Sem Estúdio 3D)"]
        DIR["Humano Diretor + Agente Arquiteto"] --> SPEC["Manifesto Declarativo + Regras C11/MSL"]
        SPEC --> BUILD["Compilação Nativa (< 2s) + Hot-Reload"]
        BUILD --> PLAYTEST["Agentes Playtesters Headless (FPS, Navegação SDF, PNG Preview, Coerência .uscar)"]
        PLAYTEST -->|Feedback Estruturado| DIR
    end

    subgraph ENGINE["Runtime 60 FPS (<= 16,6 ms/frame | Zero-GC | Zero-Copy)"]
        DNA["Camada 1: DNA Procedural & Campos\n(SDFs + SC2DSCAR/SCARNDv1 + E8-MultiShell)"]
        REN["Camada 2: Renderizador Pós-Malha\n(Raymarching SDF + GPU Splatting + Radiance Cascades)"]
        GEO["Geometria & Física Contínua\n(PointScarFlow 3D + Colisão SDF + Cayley Simplético)"]
        SIM["Camada 3: Mundo Vivo O(1)\n(SCache O(1) + .uscar v2 + Gate G0/S1/S2 + DSP Áudio)"]
    end

    subgraph BRAIN["Interface Cognitiva Pluggável (Desacoplada)"]
        TITAN["Rota A (Soberana): Titan-1024-MH4\n(SCARFD10, ~103 MiB, Zero KV-Cache)"]
        EXT["Rota B (Fallback/Híbrido): Modelo Aberto 4B-8B\n(Apache-2.0 em E8-MultiShell ~1,2 GB + .uscar v2)"]
    end

    BUILD --> DNA
    DNA --> REN
    DNA --> GEO
    GEO --> REN
    SIM --> GEO
    SIM --> REN
    BRAIN <--> SIM
```

### Princípio Inviolável de Separação
- **Leis Rígidas (100% determinísticas em C11/GPU):** física, colisão SDF, regras de combate/economia, orçamento de frame (`16,6 ms`), containers `mmap` + `CRC32` Lei 1. **A IA nunca quebra a física nem corrompe estado.**
- **Criação & Vida Emergente (conduzidas por IA):** biomas, arquitetura procedural, variações 3D (`PointScarFlow 3D`), comportamento de facções/NPCs, diálogos, missões dinâmicas e cicatrizes permanentes do mundo em `.uscar v2`.

---

## 2. Reaproveitamento Máximo da Stack `native/` (~65% Já Pronto Hoje!)

| Subsistema da Engine | O que **JÁ temos pronto** em `native/` | O que precisamos construir de novo |
| :--- | :--- | :--- |
| **Streaming & Storage Zero-Copy** | `SC2DSCAR v2/v3`, `SCARNDv1` (`10×–65×`), `Gosset E8-MultiShell`, `D4 VQ4`, Zero-Bleed, `ScarMetalZeroCopyFile` multi-janela (`<= 2 GiB`), `140 GB/s` CUDA / `3–7 GB/s` Metal | Loader de chunks espaciais octree/clipmap `bytesNoCopy` para terrenos/volumes/splats |
| **Geometria 3D Neural** | **`PointScarFlow 3D`** (`4,16 ms` no Apple M2 para nuvem esférica!), `Cayley–Woodbury` simplético ($R^T R = I$) | Condicionamento por classe de asset (rocha/árvore/prop/criatura) + renderizador de surfels/splats GPU |
| **Memória Infinita do Mundo & NPCs** | **`SCache O(1)` (`Δbytes=0`)**, **`.uscar v2`** (`RRR` online + *wipe* `< 1 ms`), **`Gate G0/S1/S2`**, `Behrens–Scharf` / `GoldenSlice` | Instanciação multi-agente (`100+` NPCs/regiões) + roteador espacial/social de eventos |
| **Cognição / Diálogo Offline** | Motor `MoS + SCache` (`Titan-1024-MH4` em andamento) + plano auditado `E8-MultiShell` sobre modelos abertos (`POC_QWEN3_32B`) | Interface C11 única `ScarWorldMind` plugando Rota A (`Titan`) ou Rota B (`4B–8B` em `E8-MS` + `.uscar v2`) |
| **Áudio & Telemetria Headless** | DSP FP64 (`scar_physics_dsp_synth.c`), writer PNG C11 zero-dep (`--preview-png`), telemetria `.stel` (`SCARTEL1`) | Mixer espacial 3D procedural (vento/passos/ambiente) + harness de avaliação visual headless |
| **Renderização & Loop de Jogo** | Shaders Metal AOT `MTLMathModeSafe`, arenas 64B `ScarScratchArena` | Janela/input/áudio **100% nativos do SO** (`AppKit/CAMetalLayer/CoreAudio` no macOS; `Vulkan` + SO no Linux/Win — zero frameworks externos, mesmo `MTLCommandBuffer` Zero-Copy!), Raymarching SDF + Splatting + Radiance Cascades, ECS C11 |

### 2.1 Ideias de Engenharia Incorporadas (Reescritas 100% Nativas em `C11/Metal/Vulkan`)
Sem importar uma linha de Dart/Flutter ou GC, absorvemos apenas os **5 padrões de alto impacto** diretamente na nossa arquitetura nativa:
1. **Pós-Processamento Físico-Atmosférico Nativo (Onda E1):** exposição física de câmera, *HDR tone mapping*, *fog* volumétrico, *god rays* e *Bloom* suave no mesmo `MTLCommandBuffer` — dá acabamento visual cinematográfico estilizado sem precisar de artistas 3D.
2. **Material/Shader Bundles com Reflexão Binária + Hot-Reload `< 1 s` (Ondas E0 & E4):** container nativo `64B`-aligned + `CRC32` com metadados de reflexão dos parâmetros de material/shader + recompilação MSL JIT (`MTLMathModeSafe`), permitindo que agentes de IA na **Forja** iterem visual e iluminação em tempo real.
3. **Cache de Sombras por Tile Invalidado por Cicatrizes `.uscar v2` (Onda E1):** cachear tiles de sombra para terreno/arquitetura SDF estática, recomputando **apenas** os tiles atingidos por entidades móveis ou novas cicatrizes geométricas CSG — economia brutal dentro dos `8,0 ms` de render.
4. **Pipeline Unificado de *Splatting* 3D GPU (Onda E2):** ordenação radix/bitônica em GPU (reusando nossas primitivas bitônicas FTZ-imunes!) para renderizar nuvens do **`PointScarFlow 3D`** e bibliotecas de splats comprimidos em **`E8-MultiShell`** sem nunca copiar dados para a CPU.
5. **Animação Procedural Hierárquica por Rotores `Cayley` (Onda E2):** grafo de nós hierárquico leve com *blending* ponderado de poses via rotores simpléticos ortogonais (`Cayley–Woodbury`), animando criaturas/personagens estilizados procedurais sem rigging manual nem arquivos FBX/glTF pesados.

---

## 3. Orçamento Físico de Tempo Real (`60 FPS` = `16,6 ms` / Frame)

| Etapa do Frame | Orçamento Alvo | Mecanismo Soberano |
| :--- | :---: | :--- |
| **1. Renderização Pós-Malha (SDF + Splats + GI)** | `<= 8,0 ms` | Raymarching hierárquico + *Radiance Cascades* + GPU Splatting com LOD contínuo |
| **2. Física & Colisão Analítica SDF** | `<= 1,5 ms` | Colisão esfera/cápsula direto na função distância SDF (**zero geração de malha de colisão!**) + rotores `Cayley` |
| **3. Streaming Zero-Copy de Chunks** | `<= 1,0 ms` | `SCARNDv1`/`SC2DSCAR` via `MTLBuffer bytesNoCopy` (sem cópia CPU$\to$GPU, zero *stutter*) |
| **4. Simulação de Mundo & Agentes `G0`/`S1`** | `<= 1,5 ms` | `100+` NPCs/facções em `G0` (`SCache O(1)` + `.uscar v2`), acordando `S1` só em surpresa |
| **5. `PointScarFlow 3D` & Diálogo `S2` (Assíncrono)** | `<= 4,0 ms` (amortizado) | Síntese 3D em fila assíncrona (`~4 ms`/asset) + geração de diálogo em stream sem travar o frame |
| **6. Áudio Procedural + HUD/UI Mínima** | `<= 0,6 ms` | DSP nativo C11 + overlay leve |
| **Memória Total Ativa (RAM + VRAM)** | **`< 2,5 GiB`** (`Titan`) / **`< 4,0 GiB`** (`4B E8-MS`) | Estritamente $\mathcal{O}(1)$ em horas de jogo (`Δbytes = 0`) |

---

## 4. Roadmap Executivo em 6 Ondas (`~10–14 Semanas` até Vertical Slice Completo)

```mermaid
flowchart LR
    E0["Onda E0 (3-5 dias)\nCore C11 + ECS + Metal Window\n+ Agent-First ABI + Headless PNG"] --> E1["Onda E1 (1-2 sem)\nMundo SDF + SCARNDv1 Zero-Copy\n+ Radiance Cascades + Cicatrizes .uscar"]
    E1 --> E2["Onda E2 (1-2 sem)\nPointScarFlow 3D + GPU Splatting\n+ Colisão SDF + Física Cayley"]
    E2 --> E3["Onda E3 (1-2 sem)\n100+ Agentes SCache O(1)/.uscar v2\n+ Gate G0/S1/S2 + ScarWorldMind"]
    E3 --> E4["Onda E4 (1-2 sem)\nA Forja (Loop Fechado de Agentes)\n+ Playtesters Headless + Direção de Arte"]
    E4 --> E5["Onda E5 (2-4 sem)\nVertical Slice Jogável (Sem Estúdio)\n+ SDK UE5/Godot + Modo World Engine"]
```

### Onda E0 — Fundação *Agent-First* & Core 60 FPS (`3–5 dias`)
- **Entregas:**
  1. Núcleo **100% nativo** (`C11/ObjC++` falando direto com `AppKit/NSWindow + CAMetalLayer + CoreAudio` no macOS — zero frameworks externos, `otool -L` limpo só com frameworks do SO): *frame-pacing* de `16,6 ms`, câmera livre/3ª pessoa, input e **ECS data-oriented em arena 64B** (zero `malloc`/GC no loop de frame), compartilhando o **mesmo `MTLDevice` e `MTLCommandBuffer` Zero-Copy** com `libscar_metal_infer`.
  2. **Modo Headless Determinístico (`--headless --frames N --dump-png`):** renderiza câmera(s) e grava PNG (reusando nosso writer C11 zero-dep) + telemetria `.stel` (`fps`, `p99_ms`, `vram_bytes`, `oob_collisions`) — **indispensável para agentes de IA "enxergarem" e testarem o mundo que criam!**
  3. **Material/Shader Bundles com Reflexão + Hot-Reload `< 1 s`:** formato binário nativo (`64B`-aligned + `CRC32`) expondo parâmetros de material/shader para agentes de IA editarem e recarregarem via MSL JIT sem reiniciar a engine.
  4. **Gate de Aceite:** `60 FPS` estáveis + modo headless determinístico bit-idêntico + `0` leaks sob ASan.

### Onda E1 — Mundo Procedural Infinito, Iluminação Atmosférica & Cicatrizes Persistentes (`1–2 semanas`)
- **Entregas:**
  1. **Terreno, Cavernas e Arquitetura por SDFs + Campos `SC2DSCAR`/`SCARNDv1`:** clipmap espacial streaming Zero-Copy (`MTLBuffer bytesNoCopy`), `10×–65×` menor que volumes brutos, com **Zero-Bleed** em água/lava/costas/interiores.
  2. **Renderizador *Raymarching* SDF + *Radiance Cascades* GI + Cache de Sombras por Tile + Pós-Processamento Atmosférico:** sombras cacheadas por tile (invalidadas só por movimento ou novas cicatrizes `.uscar v2`), iluminação global estilizada, exposição física de câmera, HDR *tone mapping*, *fog* volumétrico, *god rays* e *Bloom* suave — tudo no mesmo `MTLCommandBuffer`, sem *lightmap baking* nem artistas.
  3. **Permanência Geométrica via `.uscar v2`:** qualquer escavação, construção, cratera ou marca no cenário é salva como **operação CSG diferencial** em `.uscar v2` (indexada por coordenada espacial `E8`) — o mundo lembra permanentemente cada alteração em poucos KB!
  4. **Gate de Aceite:** voar por `4 km × 4 km` contínuos a `60 FPS` no Apple M2 com `< 512 MiB` RAM, zero *stutter* e persistência pós-restart.

### Onda E2 — Geometria Neural, *Splatting* 3D & Física Analítica SDF (`1–2 semanas`)
- **Entregas:**
  1. **Pipeline `PointScarFlow 3D` $\to$ GPU Surfel/Splat Renderer (Ordenação GPU Nativa):** gerar e instanciar vegetação, rochas, ruínas, props e criaturas estilizadas a partir de vetores latentes (`z_world`) em `~4 ms`, ordenando splats direto na GPU (primitivas bitônicas FTZ-imunes) e comprimindo bibliotecas em **`E8-MultiShell` (`1,25 bpw`)** Zero-Copy.
  2. **Física Analítica SDF + Animação Procedural Hierárquica por Rotores `Cayley–Woodbury`:**
     - Colisão de personagens, projéteis e veículos calculada **analiticamente** contra o SDF (`d(p) < r`, normal `∇d(p)`) — elimina 100% do pipeline de malhas de colisão e *navmeshes* estáticos!
     - Grafo hierárquico leve com *blending* de poses procedurais + rotações de câmera, tecidos e balanço governados por integrador simplético `Cayley` ($R^T R = I$, zero deriva/explosão, zero rigging manual).
  3. **Gate de Aceite:** cena populada com milhares de surfels/splats + personagens andando e colidindo em terreno deformável a `60 FPS`.

### Onda E3 — Ecossistema Vivo, Memória Infinita (`SCache O(1)` + `.uscar v2`) & Cognição Pluggável (`1–2 semanas`)
- **Entregas:**
  1. **Kernel Multi-Agente `G0/S1/S2`:** `100+` NPCs e facções com estado `ScarBusStateO1` compacto (`Δbytes = 0`) + cartucho `.uscar v2` individual/compartilhado (memória de eventos, rumores, preços de mercado, relações sociais, *wipe* seletivo `< 1 ms`).
  2. **Interface Cognitiva Única `ScarWorldMind` (Zero Ponto Único de Falha):**
     - Conecta **`Titan-1024-MH4`** (`SCARFD10`, `~103 MiB`) **OU** **`Qwen3-4B/8B` Apache-2.0 comprimido em `E8-MultiShell` (`~1,2 GB` Zero-Copy) + `.uscar v2`** por trás da mesma API C11 de *intent/dialogue/action-calling* (`Tsallis-1.5` + `Noble-8 QMC` + abstenção `0x00`).
  3. **Áudio Procedural Espacial C11:** síntese em tempo real de vento, passos por material do SDF, ambiência e vozes/sinais estilizados sobre o núcleo DSP FP64 existente.
  4. **Gate de Aceite:** simulação contínua de `4 horas` aceleradas (`T > 500k` eventos) com `SCache Δbytes = 0`, NPC lembrando com precisão um evento da hora 0, e `frame_time_p99 <= 16,6 ms`.

### Onda E4 — **"A Forja"**: Desenvolvimento Autônomo por Agentes de IA Sem Estúdio (`1–2 semanas`)
- **Entregas:**
  1. **Linguagem/Manifesto de Mundo Amigável a Agentes (`ScarWorld Blueprint`):** descrição compacta e verificável de biomas, paletas de cor/iluminação, gramáticas arquiteturais (L-systems/WFC sobre SDFs), perfis de facções, regras de economia e objetivos.
  2. **Loop Fechado de Auto-Teste & Refinamento Visual:**
     - Agentes criam/editam o blueprint $\to$ compilam `< 2 s` $\to$ disparam **playtesters autônomos headless** que:
       - verificam navegabilidade (nenhum ponto de interesse preso em parede SDF),
       - medem `FPS`, `p99`, memória e estabilidade física,
       - geram mosaicos PNG em múltiplos horários do dia/ângulos para avaliação visual automatizada (contraste, silhueta, legibilidade de espaço),
       - testam conversas/memória dos NPCs contra invariantes da história.
  3. **Biblioteca de Direção de Arte Procedural (Anti-"Sopa Procedural"):** sistemas prontos de harmonia cromática, proporção arquitetural, densidade de vegetação por altitude/umidade e *storylets* reativos ancorados na memória `.uscar v2`.
  4. **Gate de Aceite:** partir de um prompt de alto nível (*"arquipélago vulcânico com 3 facções, comércio marítimo e um mistério investigativo"*) e gerar uma área jogável coerente, bonita e testada em `< 1 dia`, sem tocar num editor 3D manual.

### Onda E5 — Vertical Slice Emblemático ("Cavalo de Troia") & Empacotamento Comercial (`2–4 semanas`)
- **Entregas:**
  1. **1 Experiência / Jogo Jogável Completo (criado por 1 Diretor + Agentes na Forja):**
     - **Conceito ideal para brilhar na nossa tecnologia:** um **sandbox investigativo / sobrevivência social numa ilha procedural viva** — estética estilizada atmosférica (SDF + *Radiance Cascades* + surfels), `25–30` NPCs com rotinas e memória episódica infinita offline (`.uscar v2`), cenários deformáveis e persistentes, rodando a **`60 FPS` num MacBook sem internet em `< 500 MB` no disco**!
  2. **Empacotamento Multi-Mercado:**
     - **Mercado 1 (Entretenimento):** demo pública/Steam/itch.io provando ao vivo que 1 pessoa + IA + `ScarWorld` cria mundos vivos impossíveis em engines tradicionais.
     - **Mercado 2 (Middleware B2B):** exportar o módulo de streaming (`SC2DSCAR`/`SCARNDv1`/`E8-MS`) e o módulo de NPC offline (`.uscar v2` + `SCache O(1)`) como **plugins Godot 4 / Unreal 5**.
     - **Mercado 3 (Simulação / Digital Twins / Robótica):** modo *World Engine* determinístico com telemetria `.stel` e ambientes procedurais infinitos para treino/avaliação de agentes offline.

---

## 5. Matriz de Riscos & Mitigações

| Risco | Probabilidade | Mitigação Embutida no Roadmap |
| :--- | :---: | :--- |
| **"Sopa procedural" (mundos sem alma)** | Alta se ignorado | Foco em **consequência permanente** (`.uscar v2` geográfico + social) + biblioteca de direção de arte estilizada na Onda E4 |
| **`Titan-1024-MH4` não atingir diálogo aberto forte** | Média | **Zero bloqueio:** `ScarWorldMind` (Onda E3) aceita `Qwen3-4B/8B` Apache-2.0 em `E8-MultiShell` + `.uscar v2` como substituto imediato |
| **Performance de *Raymarching* SDF em cenas densas** | Média | BVH/octree espacial de bounding boxes + `SCARNDv1` *distance-field cache* + *Radiance Cascades* em resolução adaptativa |
| **Portabilidade além de macOS Metal** | Baixa-Média | Isolar `ScarRenderBackend` desde a Onda E0 (`Metal` primeiro para máxima velocidade de iteração; `Vulkan` + `CUDA` na Onda E5 para PC/Linux) |
| **Física caótica com conteúdo gerado por IA** | Média | Separação rígida: leis físicas e validação de colisões/alcance rodam nos playtesters headless da Onda E4 antes de aceitar qualquer geração |

---

## 6. Sincronização com o Plano Atual do Titan (`Titan-1024-MH4`)

Não há conflito entre as duas frentes — elas se retroalimentam:
1. **Concluir o plano `Titan-1024-MH4` (`SCARFD10`, Fases 1–4 + provas de fogo `MQAR` e mini *scaling curve*):** entrega `E8-MultiShell` nativo, `SCache` multi-head intercalado e valida se o cérebro 100% soberano escala (e mesmo se usarmos a Rota B para diálogo, **todas** as otimizações de `E8-MultiShell`, `.uscar v2`, `SCache O(1)` e Metal Zero-Copy alimentam diretamente a `ScarWorld`).
2. **Assim que o treino longo do Titan estiver rodando em background (ou logo após a validação *fail-fast*):** abrir a **Onda E0** da `ScarWorld` (`3–5 dias`) — em ~2 semanas já teremos os primeiros mundos SDF + `SCARNDv1` Zero-Copy renderizando a 60 FPS no Mac!
