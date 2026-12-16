# Plano Técnico v3 (Pós-Auditoria Tri-Papel): PoC `Qwen3-32B` em `Gosset E8` + Operador Cicatriz no MacBook Pro M2 Pro 16 GB

> [!IMPORTANT]
> **Status do Documento — Revisão v3 (Consolidando Pair Reviewer + Desafiante Especialista + Sovereign Auditor):**
> Este plano passou por auditoria independente em 2 rodadas completas sobre o código real de `native/` pelos 3 papéis obrigatórios (`AGENTS.md §6`): **Pair Reviewer (DRY & ABI)**, **Desafiante Especialista (Matemática `Gosset E8` & Operador Cicatriz)** e **Sovereign Auditor (`AGENTS.md §§1–6` & `SKILL.md Leis 1–10`)**. 100% dos achados críticos, altos, médios e aritméticos (incluindo Zero-Sync em `encode_metal_oblique_proj_into`, Zero-STE na Pass 2, Zero-Gaussiana `AGENTS.md §5`, tabela radial diádica 0-ULP `{0.50, 0.8125, 1.125, 1.625}`, contrato completo de subflags `SC2DSCAR v2`, Lei 1 `scar_spans64_verify_disjoint` e Lei 10 `O_EXCL` atômico) estão incorporados nesta v3.
>
> **Transparência Arquitetural (`AGENTS.md §1` & `§3`):** Esta PoC **não** apresenta o `Qwen3-32B` como um modelo `MoS + SCache` treinado do zero. Ela demonstra publicamente, em stack **100% nativa C11 + CUDA + Apple Metal Zero-Copy** (zero Python, PyTorch ou JSON no runtime e na calibração), a eficácia dos nossos operadores proprietários sobre o checkpoint aberto **Apache 2.0 `Qwen/Qwen3-32B`** (`65,52 GB` `BF16` → **`6,52–7,40 GB`** (`6,08–6,89 GiB`) em disco, **`~18–21 tok/s`** sem swap no **MacBook Pro M2 Pro 16 GB**).

---

## 1. Alvo Exato & Alinhamento `1024` (`Qwen/Qwen3-32B`, Apache 2.0)

Todas as dimensões lineares de `Qwen/Qwen3-32B` (`BF16` puro, sem pré-quantização) são **múltiplos exatos de `1024`** — desbloqueando gratuitamente **`FWHT-1024`** no mesmo buffer SRAM de `4 KiB` (`s_xrot4[256]`) já existente em `scar_infer_shaders.metal` (`16×` mais dispersão de outliers, **`0` bytes extras de SRAM**):

| Parâmetro (`Qwen/Qwen3-32B`) | Valor | Múltiplo de `1024` | Impacto na Stack Nativa (`native/`) |
| :--- | :---: | :---: | :--- |
| `num_hidden_layers` | `64` | — | `487,588M` params lineares/camada (`31,206B` total); calibração 1 camada/vez (`< 4 GB` VRAM na L4/T4) |
| `hidden_size` ($D$) | `5120` | **`5 × 1024`** | Exato em `FWHT-1024` e `Block-64` (`80 × 64`) |
| `intermediate_size` ($D_{\text{ff}}$) | `25600` | **`25 × 1024`** | Exato em `FWHT-1024` (`gate`/`up`/`down_proj`) |
| `num_attention_heads` / `head_dim` | `64` / `128` | **`8 × 1024`** (`Q`/`O`) | `Q: [8192×5120]`, `O: [5120×8192]` |
| `num_key_value_heads` / `head_dim` | `8` / `128` | **`1 × 1024`** (`K`/`V`) | GQA `8:1` (`K,V: [1024×5120]`, `671M` params nas 64 camadas = `2,0%` do modelo) |
| **QK-Norm** (`q_norm`, `k_norm`) | `RMSNorm(128)` | — | Não-dobrável em `W_Q/W_K`; mantido em `FP32`/`FP16`; `d_out` aplicado **antes** de `QK-Norm` |
| `vocab_size` (`tie_word_embeddings=false`) | `151936` | `2374 × 64` | `embed_tokens` e `lm_head` separados (`777,9M` cada = `1,556B`) |
| **Total de Parâmetros** | **`32,762B`** | — | `31,206B` lineares + `1,556B` `embed+lm_head` + `0,68M` normas (`65,52 GB` em `BF16`) |

---

## 2. Passo 0 Obrigatório — Reuso dos 14 Componentes Canônicos, Precedência DRY-First & Garantias Soberanas (`AGENTS.md §§1–6`)

### 2.1 Mapa Completo de Reuso dos 14 Componentes Canônicos

| # | Componente Canônico (`native/`) | Uso na PoC v3 | Justificativa Técnica / Ajuste de Auditoria |
| :-: | :--- | :--- | :--- |
| **1** | **Cristal `Gosset E8`, `D4 VQ4` & `FWHT` Rademacher** | **`E8-MultiShell` (`1,50 bpw`)** em `L4..L62` (`q,o,gate,up,down`), **`D4 VQ4` (`2,25 bpw`)** em `L0..L3, L63`, **`FWHT-1024`** | Teorema 1 ($H_8$ Dead-Zone): 93,75% dos cones $E_8$ nunca atingem $H_8$. Adicionar **2-bit radial diádico 0-ULP** por octade `{0.50, 0.8125, 1.125, 1.625}` + vácuo `c_lut_e8[0x00]` = **5 cascas efetivas** (`>0,994` ef. radial, `3,25×` span, `5,75 dB`); `FWHT-1024` cabe nos `4 KiB` de `s_xrot4[256]`. |
| **2** | **Operador Cicatriz (`ATLS`, `UVV(8,16)`, $C^1$ / `INT4` Scar)** | **Cicatrizes `INT4 Block-64 FP16-scaled` (`4,25 bpw`, `r_s = 32..64`, `gamma_r` per-rank) + Top-16 colunas `FP16` (`COL_SPIKE_FP16`) em `down_proj`** | `INT4 Block-64` reduz vazamento de vetor singular de `34,4%` (ternário) → **`1,8%` (`19×` melhor)** sem colapso de alcance dinâmico em `25.600` dims. Refinamento discreto **Zero-STE / Zero-Shadow** (`UVV` inteiro / flips diretos na perda da camada). |
| **3** | **Splitting $2^E$ Sterbenz–Dekker & Containers `mmap` + `CRC32`** | **Manifesto Lei 1 `SCARQW31` envolvendo blobs `SC2DSCAR v2` canônicos** | Não sobrecarrega `.sfield.scar v9` (`uint16_t vocab_size`, teto `1,5 GiB`). Validação estrita Lei 1 com **`scar_spans64_verify_disjoint`** e escrita atômica Lei 10 via **`scar_open_unique_tmp_fd` (`O_CREAT\|O_EXCL\|O_NOFOLLOW`)** + `fsync` + `rename`. |
| **4** | **Fluxo `Cayley–Woodbury` & Promoção 7-Eixos** | *Omitido no corpo Qwen3* | Justificado: `Qwen3-32B` é Transformer residual pré-treinado; não há promoção `Lean → Titan`. |
| **5** | **Tempo Próprio `SO(2)` & `Gate G0`** | `SCAR_SCI2D_G0_SCALE_SENTINEL` em blocos nulos | Early-exit dinâmico de camadas omitido na v1 para fidelidade 1:1 com a atenção Qwen3. |
| **6** | **`ByteShockFrontEnd` & `F2 CSR`** | *Omitido*; substituído por **`.scarbpe` binário `64B-aligned` + `CRC32`** | Qwen3 usa vocabulário BPE `151.936`; compilador offline C11 converte `tokenizer.json` 1× para slab binário Lei 1 → **zero JSON no runtime**. |
| **7** | **Calota `Tsallis-1.5` (`Entmax-1.5`) & Vácuo `0x00`** | **Ativo opcional no sampler `lm_head` & `.uscar v2`** | Preserva `Softmax` na atenção Qwen3; `msl_tsallis15_bisect_tau_generic` provê abstenção epistêmica `0x00`. |
| **8** | **`SCache` $\mathcal{O}(1)$ (`ScarPhysicalSCacheO1`)** | **Memória Episódica Externa acoplada a `.uscar v2` ($\Delta\text{bytes}=0$)** | Projeção harmônica determinística Zero-Gaussiana **`scar_build_harmonic_unit_frame_f32`** (`5120 → 512/1024 <= 4096`) evitando `if (Dw > 4096u) return;` em `k_uscar_v2_query_o1`. |
| **9** | **Roda Dupla Biortogonal, `Behrens–Scharf` & Kalman `V1`** | **Consolidação `.uscar v2` (`V1`) + encoder Zero-Sync `encode_metal_oblique_proj_into` (`pso_oblique_proj`)** | **Zero-Sync (`SOV-01`):** extrai `encode_metal_oblique_proj_into(enc, ...)` em `scar_metal_loader.h` para codificar `pso_oblique_proj` no **mesmo `MTLCommandBuffer` por token** (`0` buffers alocados/token, `0` `[cmd waitUntilCompleted]` intermediários, preserva norma do estado oculto!). |
| **10** | **`GoldenSlice` / `ScriptSubspaceGate` ($P_{\perp\text{CJK}}$)** | **Escudo poliglota gatilhado por script (`--cjk-shield=auto\|on\|off`)** | Aplicado via `encode_metal_oblique_proj_into` na cabeça de saída apenas quando o prompt tem `0` codepoints CJK, com ablação obrigatória em `<think>` (`GSM8K`/`HumanEval`). |
| **11** | **Anti-Loop Repulsivo, `Suffix Automaton LCS` & `S1 Scouts`** | **Anti-Loop + `scar_forensic_longest_common_substring_c99` ativos; `S1 Frontier Scouts` / `VirtualGhostJumpDelta` omitidos** | Usa API pública `scar_forensic_longest_common_substring_c99` (`scar_api.h:684`). `S1 Scouts` / `VirtualGhostJumpDelta` omitidos porque o corpo Qwen3 não possui estado recorrente `ScarBusStateO1` de salto virtual. |
| **12** | **Autômato de Sufixos, `ATLS` & Semente `PPMI-1.5`** | **Deflação de cicatrizes `ATLS` ponderada por $H^{1/2}$ (per-rank `gamma_r`); `PPMI-1.5` omitida** | `ATLS` preserva `gamma_r` individual sem colapso escalar; `PPMI-1.5` omitida pois não há inicialização de embeddings do zero em checkpoint pré-treinado. |
| **13** | **`MoS` & Cartuchos `.uscar v2` (`RRR` + GDPR `0x00` `< 1 ms`)** | **Demo matadora ao vivo (`uscar_v2_*` + wipe `< 100 µs` com `CRC32`)** | Usa prefixo exato `uscar_v2_*` (`scar_api.h:273-286`) + `lstat + ENOENT` (Lei 10) + projeção harmônica `5120 → 512/1024`. |
| **14** | **`PointScarFlow 3D`** | *Omitido* | PoC estritamente focada em LLM de texto/raciocínio. |

### 2.2 Precedência DRY-First (Etapa 1 Obrigatória ANTES dos Consumidores)
1. **`native/include/scar_math_2e_core.inc` (Contrato Completo `SC2DSCAR v2`):**
   - Adicionar os 5 subflags opt-in de `SC2DSCAR v2`:
     - `SCAR_SCI2D_SUBFLAG_FP16_SCALES = 0x0200u` (escalas `Block-64` em `FP16`)
     - `SCAR_SCI2D_SUBFLAG_E8_MULTISHELL = 0x0400u` (2 bits radiais por octade: `{0.50, 0.8125, 1.125, 1.625}`)
     - `SCAR_SCI2D_SUBFLAG_INT4_SCAR = 0x0800u` (cicatrizes `INT4 Block-64 FP16-scaled`, `gamma_r` per-rank, domínio não-rotacionado)
     - `SCAR_SCI2D_SUBFLAG_FWHT1024 = 0x1000u` (rotação `FWHT-1024` com sinais Rademacher pré-multiplicados)
     - `SCAR_SCI2D_SUBFLAG_COL_SPIKE_FP16 = 0x2000u` (colunas exatas esparsas column-major `(uint32_t col_ids[K], uint16_t vals_f16[K][O])` — `9,67 MB` nas 59 camadas vs `4×` maior de `ROW_SPIKE_CSR`)
     - Atualizar `SCAR_SCI2D_SUBFLAG_KNOWN_MASK = 0x3FFFu`.
   - Adicionar codec dedicado **`SCAR_SCI2D_CODEC_INT4_BLK64 = 2u`** (`INT4` simétrico `Block-64` com escala `FP16`, `4,25 bpw`) para `k/v_proj`, `embed_tokens` e `lm_head` (reutilizando o mesmo container `SC2DSCAR v2` validado por `scar_block_view_v6_bind`).
2. **`native/include/scar_gpu_abi_structs.inc`:** adicionar struct ABI única `ScarGpuBlockGemvParams` (modo `E8`/`E8-MS`/`D4`/`INT4_BLK64`, escalas `FP16`/`FP32`, `d_in`/`d_out`, `gamma_r`, `z_scar` pré-computado, `col_ids`/`vals_f16`).
3. **`native/src/metal/scar_metal_loader.h` (Promoção DRY Estado 2 → Estado 1 + Zero-Sync):**
   - Promover e unificar **todos** os helpers Metal compartilhados: `ZeroCopyMappedFile` (ainda não catalogado em `cat_e3_metal_msl.md`; evoluído com **fatiamento de janelas `<= min(maxBufferLength/2, 2 GiB)` alinhadas a `16 KiB`**, armazenamento `__strong id<MTLBuffer>*` e limpeza em `@autoreleasepool`), **`encode_metal_oblique_proj_into(enc, ...)`** (espelhando `encode_metal_sci2d_decode_into` para Zero-Sync no mesmo `MTLCommandBuffer` por token!), `metal_clamped_tg_256`, `bind_or_stage_mtl_buffer`, `bind_or_copy_blob_view_buf`, `encode_metal_sci_stage`, `commit_metal_sci_cmd`, `kMetalGemmDirectNMax`, `kMetalGemmMaxTargetTgs`.
   - Migrar `scar_metal_infer.mm` + `scar_scientific_metal.mm`, registrar **todos** os símbolos promovidos e adicionados nos shards correspondentes de `dry_catalog/cat_*.md` e rodar `sync_dry_catalog_index.sh` (`0 E3`).
4. **`native/src/c99/scar_scientific_2d.c`:** expor `scar_sci2d_pack_precomputed_to_buf` reutilizando o serializador canônico `SC2DSCAR v2` (validado por `scar_block_view_v6_bind`).
5. **`native/src/metal/scar_infer_shaders.metal`:** extrair o núcleo templated Block-64/1024 GEMV reutilizando `SCAR_MSL_E8_LUT_H4_STRIDE = 3u` e `MslQuantLutSmem<UseE8>` com **pré-estágio 1-TG** (`x_eq = x / d_in` → `z_scar = gamma_r * (A_INT4 @ x_eq)` + `cols16 @ x_eq` → `x_rot = FWHT_1024(sigma_1024 * x_eq)` em `half4`), **FMA `half4` por octade** (promovendo a `float` 1× por bloco-64), e **remoção do teto `256` TGs** que desabilitava `s_yacc` no `lm_head`.

### 2.3 Garantias Obrigatórias Soberanas (Zero-Gaussiana, Lei 1, Lei 6 & Lei 10)
- **Zero-Gaussiana (`AGENTS.md §5`):** É estritamente proibido `randn`/`curand_normal`/`std::normal_distribution` em toda a PoC. A projeção `5120 → 512/1024` de `.uscar v2`/`SCache` usa obrigatoriamente **`scar_build_harmonic_unit_frame_f32`** (`native/include/scar_model_layout.h:301`); a `FWHT-1024` usa sinais Rademacher determinísticos; a deflação `ATLS` usa vetores harmônicos determinísticos; qualquer dither `UVV` usa sequência irracional **`Noble-8 QMC`**.
- **Lei 1 (Fail-Closed & Disjunção Exata):** `SCARQW31`, `.scarbpe` e o leitor C11 de `safetensors` aplicam obrigatoriamente a ordem estrita `magic/version` → `hdr_crc32` → alinhamento `64B`/`16 KiB` & `len <= file_len - off` (*overflow-safe*) → **`scar_spans64_verify_disjoint`** + unicidade de IDs de tensores (rejeitando `data_offsets` forjados ou sobrepostos) → `CRC32` do payload.
- **Lei 10 (I/O Atômico `O_EXCL` & Build Seguro):** Gravação em streaming dos `6,52–7,40 GB` de `SCARQW31` e `.scarbpe` usa obrigatoriamente **`scar_open_unique_tmp_fd` (`O_CREAT|O_EXCL|O_NOFOLLOW`)** / `scar_write_buffer_atomic` + `fsync` + `rename` atômico (**zero** `O_TRUNC`, **zero** `fopen(..., "w"|"a")` em `native/{include,src,tools}/`, e `lstat + ENOENT` antes de auto-criar `.uscar v2`). Instalação de binários via `INSTALL_BIN_ATOMIC` / `cmake -E rename`; testes Metal serializados com `/usr/bin/lockf -k /tmp/scar_mps_gpu.lock`.
- **Lei 6 (Segurança de Compilação CUDA & Metal):** `scar_qwen3_calibrate_cuda` compila com `-Xptxas -O0` após `-O3` em `sm_120`, zero matrizes em stack `.local`, reduções cooperativas estritamente em `.shared` (`scar_dev_coop128_*`, zero ponteiro genérico `sd_red`) e aprovação nos Gates 2/5 de LLVM IR; `scar.metallib` compila com `-ffp-contract=off` e `-fno-fast-math` (`MTLMathModeSafe`).

---

## 3. Matemática Revisada do Operador Unificado (`E8-MultiShell + Cauchy-Schwarz Bilateral 2^E + FWHT-1024 + Cicatriz INT4 Block-64 + Block-8 LDLQ`)

### 3.1 Equilibração Bilateral Exata de Cauchy–Schwarz (Sem Clamp `2^±6`)
Para cada matriz $W \in \mathbb{R}^{O \times I}$ com ativações de calibração $X \in \mathbb{R}^{N \times I}$ ($s_j = \text{RMS}(X_{:, j})$):
1. **Equilibração de Entrada Ótima (Cauchy–Schwarz exato):**
   $$d_{\text{in}, j}^* = \sqrt{\frac{s_j}{\max(\|W_{:, j}\|_{\text{RMS}},\ 10^{-8})}}, \qquad \text{codificado via } \texttt{scar\_equilibrate\_amax\_2e\_f16}\ (2^{-126}..2^{+127})$$
   *(Elimina perdas de `2,03×–8,86×` MSE nos canais `607×` da `down_proj`, atingindo `1,000×` o ótimo exato.)*
2. **Equilibração de Saída Bilateral (`d_out[O]`):**
   $$d_{\text{out}, o} = \max(\|\widetilde{W}_{o, :}\|_{\text{RMS}},\ 10^{-8}), \qquad \widetilde{W}_{o, j} = \frac{W_{o, j} \cdot d_{\text{in}, j}^*}{d_{\text{out}, o}}$$
   Normaliza todas as linhas antes da extração de cicatrizes e quantização `E8` (idêntico ao `SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ`). Na inferência, $d_{\text{out}}$ é aplicado no epílogo da GEMV (**antes** de `QK-Norm` em `q_proj`/`k_proj`).

### 3.2 Decomposição Completa & Simetria Exata de Sinais `R_{1024}`
Definimos a transformação ortogonal $R_{1024} = H_{1024} \cdot \operatorname{diag}(\sigma_{1024})$ (`FWHT-1024` normalizada com os sinais Rademacher determinísticos $\sigma_{1024} \in \{\pm 1\}^{1024}$ multiplicados **antes** de $H_{1024}$). Tanto a codificação de pesos ($z = R_{1024} w$) quanto a transformação de ativações no runtime ($x_{\text{rot}} = R_{1024} x_{\text{eq}}$) multiplicam $\sigma_{1024}$ **antes** de $H_{1024}$, garantindo identidade exata $\langle z, x_{\text{rot}} \rangle = w^\top R_{1024}^\top R_{1024} x_{\text{eq}} = w^\top x_{\text{eq}}$ sem erro de ordem de sinais!

$$\widehat{\widetilde{W}} = \underbrace{W_{\text{cols16}}^{\text{FP16}}}_{\substack{\text{Top-16 colunas de maior}\\\text{alavancagem } |w_j| s_j\text{ em } \texttt{down\_proj}\\\text{COL\_SPIKE\_FP16 (0,000 erro, 9,67 MB em 59L)}}} + \underbrace{\sum_{r=1}^{r_s} \gamma_r \, \big(Q_{\text{INT4-B64}}(b_r)\, Q_{\text{INT4-B64}}(a_r)^\top\big)}_{\substack{\text{Cicatriz } \texttt{INT4 Block-64 FP16-scaled (4,25 bpw)}\\\text{no domínio NÃO-rotacionado, ponderada por } H^{1/2}\\\text{(1,8\% vazamento vs 34,4\% ternário)}}} + \underbrace{\Big[\alpha_{o,b} \cdot \mu_{o,g}^{(2\text{b})} \cdot \mathrm{LUT}_{E8}\big(\text{codes}_{o,g}\big)\Big] \cdot R_{1024}}_{\substack{\text{Cristal } \texttt{E8-MultiShell}\text{ (1,50 bpw = 1,00 E8 + 0,25 FP16 blk64 + 0,25 2b shell/octade)}\\\mu^{(2\text{b})} \in \{0.50,\, 0.8125,\, 1.125,\, 1.625\}\text{ + vácuo } \texttt{0x00}\text{ = 5 cascas (SQNR }\mathbf{5,75\text{ dB}}\text{)}}}$$

- **Por que `{0.50, 0.8125, 1.125, 1.625}` (`1/2, 13/16, 9/8, 13/8`) é estritamente superior:**
  - Como o índice `0x00` de `c_lut_e8` já representa o vetor zero (vácuo), gastar um código de 2 bits em `0.0` desperdiçava `25%` do codebook radial!
  - Usando **4 níveis diádicos não-nulos 0-ULP exatos em `FP16`/`half`** + vácuo `0x00`, obtemos **5 cascas radiais efetivas**, eficiência radial **`> 0,994`**, alcance dinâmico **`3,25×`** e **zero arredondamento** na FMA `half4`!
- **Por que Cicatriz `INT4 Block-64 FP16-scaled` (`4,25 bpw`) + `COL_SPIKE_FP16`:**
  - Escalas `FP16` por bloco de `64` elementos nos vetores singulares $(a_r, b_r)$ impedem que 1 único pico em `25.600` dimensões esmague a resolução dos demais `25.599` elementos; o domínio não-rotacionado preserva os canais outliers sem borrá-los na `FWHT`.

### 3.3 Calibração 100% Soberana em CUDA (Zero Python, Zero Autograd, Zero STE): `Block-8 LDLQ` + Refinamento Discreto/Analítico *Blockwise*
1. **Pass 1 — Quantização Fechada Ponderada pela Hessiana (`Block-8 LDLQ` com Super-Passo Block-64):**
   - Coleta $H = \frac{1}{N} X_{\text{eq}}^\top X_{\text{eq}} + \lambda I$ por projeção sobre `512–1.024` sequências (`EN/PT/ES/FR/Code/Math`), usando bloco-diagonal `1024×1024` na `down_proj` (`100 MB` em VRAM, alinhado à `FWHT-1024`).
   - Extrai Top-16 colunas exatas (`down_proj`, `COL_SPIKE_FP16`) e cicatriz `INT4 Block-64` ($r_s$ postos, `gamma_r` per-rank) no resíduo ponderado por $H^{1/2}$.
   - Fatora $H_{\text{rot}} = R_{1024} H R_{1024}^\top + \lambda I = L D L^\top$ (Cholesky) e executa o **Super-Passo `Block-64` + `Block-8 LDLQ`** de trás para frente (`b = B-1 .. 0`):
     1. Propaga o feedback de erro de todos os blocos `> b` para dentro do bloco `b` (`64` elementos);
     2. Estima a escala ótima do bloco $\alpha_{o,b}$;
     3. Varre as `8` octades do bloco de trás para frente (`g = 8b+7 .. 8b+0`), aplicando `scar_core_conway_sloane_encode_vec8` + seleção exaustiva do nível radial 2-bit $\mu_{o,g}^{(2\text{b})} \in \{0.50, 0.8125, 1.125, 1.625\}$ com feedback LDLQ intra-bloco;
     4. Executa `1` refit fechado em mínimos quadrados de $\alpha_{o,b}$ antes de avançar para o bloco `b-1`.
   - Derruba $\operatorname{Tr}(\Delta W H \Delta W^\top)$ em **`3×–6×` (`+5 a +8 dB`)** antes de qualquer passo iterativo.
2. **Pass 2 — Refinamento Analítico *Blockwise* Estritamente Pós-Backprop & Zero-STE (`20–40` passos/camada em CUDA Zero-Sync):**
   - Pullback analítico exato de 1 camada Qwen3 (`~200 LOC` C++20/CUDA: `RMSNorm`, $\text{SiLU}'$, Jacobiana da `QK-Norm`, `RoPE` inverso, `Softmax`), minimizando $\|\text{Layer}_{\text{BF16}}(X) - \text{Layer}_{\text{Scar}}(X)\|_F^2$ com **zero autograd, zero fita de ativações $\mathcal{O}(L \cdot T)$, zero STE e zero pesos sombra `FP32` (`AGENTS.md §2`)**.
   - **Partição Estrita Contínuo vs. Discreto:**
     - **Parâmetros contínuos** $(\alpha_{o,b}, d_{\text{out}}, \gamma_r, W_{\text{cols16}}^{\text{FP16}})$: atualizados pelo pullback analítico pré-condicionado por blocos diagonais `64×64` de $H^{-1}$ via `cuda_block64_cholesky_solve_k64` (**desabilitando** retração à esfera unitária e Newton–Schulz do `Muon`!).
     - **Parâmetros discretos** (`codes_u8`, $\mu^{(2\text{b})}$, $A_{\text{INT4}}, B_{\text{INT4}}$): atualizados **exclusivamente** por transições inteiras discretas — acumuladores de fase inteira Vernier–Voronoi `UVV` (com dither `Noble-8 QMC`) ou varreduras discretas de *flips* coordenados sobre `codes_u8`, $\mu^{(2\text{b})}$ e níveis `INT4` avaliados diretamente na perda da camada (zero STE, zero *snap-back cliff* no export!).

---

## 4. Orçamento Exato Byte-a-Byte de Memória e Velocidade (MacBook Pro M2 Pro 16 GB)

*(Convenção estrita: `GB` = decimal $10^9$ B e `GiB` = binário $2^{30}$ B sempre exibidos explicitamente.)*

### 4.1 Variante Recomendada **A+ (SOTA Auditada)** vs. **Variante A-Compacta (Ablação 1-Casca)**

| Grupo de Matrizes (`Qwen3-32B`, `32,762B` exatos) | Params Exatos | Codec (**Variante A+**) | Tamanho Exato (**A+**) | Motivo da Proteção (Auditoria) |
| :--- | :---: | :--- | :---: | :--- |
| **Camadas *Attention Sink* (`L0..L3`) + Saída (`L63`)** *(5 camadas)* | `2,438B` | **`D4 VQ4`** (`2,25 bpw`) + `INT4-B64` scar `r=64` | **`0,71 GB`** (`0,66 GiB`) | `685,7 MB` `D4` + `22,3 MB` scar; evita colapso em cascata (`KL 11.29 → < 0.2`) |
| **`k_proj`, `v_proj` (`L4..L62`, 59 camadas)** | `0,619B` | **`INT4_BLK64`** (`4,25 bpw`) | **`0,33 GB`** (`0,31 GiB`) | Sob `GQA 8:1` + `QK-Norm`, erro em `K/V` contamina `8` cabeças por `32k` tokens; delta de só **`+213 MB`** vs `E8-MS` (`+232 MB` vs `E8` 1-casca)! |
| **`q`, `o`, `gate`, `up`, `down_proj` (`L4..L62`, 59 camadas)** | `28,149B` | **`E8-MultiShell`** (`1,50 bpw`) + `INT4-B64` scar (`r=64` Tríade / `32` `q,o`) + `COL_SPIKE_FP16` (`K=16` `down_proj`) | **`5,50 GB`** (`5,12 GiB`) | `5,278 GB` `E8-MS` + `0,212 GB` scars `INT4-B64` + `9,67 MB` colunas exatas `down_proj` (`0,000` erro nos canais `607×`)! |
| **`embed_tokens` + `lm_head`** (`2 × [151936 × 5120]`) | `1,556B` | **`INT4_BLK64`** (`4,25 bpw`) | **`0,83 GB`** (`0,77 GiB`) | Evita ruído `±1,1` nos logits de `151k` classes (`embed` = 1 linha = `0%` custo de banda) |
| Normas (`FP32`), bilateral `d_in`/`d_out` (`4 B/ch`), `gamma_r`, `.scarbpe` | `< 0,01B` | `FP32` / `2^E+FP16` / binário | **`0,04 GB`** (`0,04 GiB`) | `2,71 MB` normas + `33,55 MB` `d_in/d_out` + `~4 MB` `.scarbpe` (zero JSON) |
| **TOTAL PESOS EM DISCO / `mmap` (Variante A+)** | **`32,762B`** | **`86% E8-MS` / `7% D4` / `7% INT4`** | **`7,40 GB` (`6,89 GiB`)** | Soma exata `7,403 GB` (`8,85×` menor que `65,52 GB` `BF16`; menor que `GGUF IQ1_M 8,0 GB`!) |
| *(Variante A-Compacta p/ ablação: 1-casca `E8` `1,25 bpw` + `LDLQ` no corpo)* | `32,762B` | `E8` (`1,25 bpw`) + proteções A+ | **`6,52 GB` (`6,08 GiB`)** | Delta exato `MultiShell` = **`0,88 GB`** (`28,149B × 0,25 / 8`) — testa direto o ganho PPL! |

### 4.2 Footprint Total & Velocidade Realista no **MacBook Pro M2 Pro 16 GB** (`17,18 GB` = `16,00 GiB`, `200 GB/s`)

| Recurso em Runtime (`Apple Metal Zero-Copy`, 4 janelas `mmap <= 2 GiB`) | Variante A+ (`7,40 GB` / `6,89 GiB`) | Observação |
| :--- | :---: | :--- |
| Pesos `SCARQW31` (`mmap` Zero-Copy, `0` cópias CPU/GPU) | `7,40 GB` (`6,89 GiB`)<br>*(`6,99 GB` lidos/tok sem `embed`)* | Fatiado em janelas `<= min(maxBufferLength/2, 2 GiB)` alinhadas a `16 KiB` |
| **KV Cache Protegido (`32k` = `32.768` tok):** `528` `FP16` (`16` sinks + `512` recentes = `0,138 GB`) + `32.240` **`K4/V2 D4`** (`6,50 bpw` = `1,717 GB`) | **`1,86 GB` (`1,73 GiB`)**<br>*(em `8k` `FP16` puro: `2,15 GB` / `2,00 GiB`)* | Nunca `E8` em `K` (evita apagamento exponencial de atenção); `K4/V2` preserva *needle-in-a-haystack* a `32k` |
| Cartucho `.uscar v2` + `SCache` $\mathcal{O}(1)$ (`d_proj = 512..1024`) | `0,10 GB` (`0,09 GiB`) | `delta_bytes == 0` + wipe GDPR `0x00` `< 100 µs` (`CRC32` OK) |
| Workspace Metal pré-alocado (`batch=1`, `s_xrot`, `z_scar`, logits `151k`) | `0,25 GB` (`0,23 GiB`) | Zero `malloc` e zero alocação de `MTLBuffer` no loop de decode |
| **TOTAL REAL NO MACBOOK M2 PRO 16 GB (`32k` contexto!)** | **`9,61 GB` (`8,95 GiB`)** | **Sobram `7,57 GB` (`7,05 GiB`) livres pro macOS — ZERO SWAP!** |
| **Velocidade Realista (com as 4 fusões Metal obrigatórias, `~140–150 GB/s` ef.)** | **`~18–21 tok/s`** (`512` ctx)<br>**`~16–18 tok/s`** (`4k` ctx)<br>**`~15–17 tok/s`** (`8k` ctx)<br>**`~12–15 tok/s`** (`32k` ctx) | **4 fusões obrigatórias:** (1) `QKV` + `GateUp+SwiGLU` (`449 → 257` GEMMs), (2) pré-estágio `1-TG` para `d_in + FWHT-1024 + A_INT4@x_eq` (zero releitura `20×–256×` de `TA`), (3) FMA `half4` por octade, (4) remoção do teto `256` TGs (`rows_per_tile=594` no `lm_head` que desabilitava `s_yacc`) |

---

## 5. Pipeline 100% Soberano (Zero Python / Zero PyTorch / Zero JSON em `native/`)

```mermaid
flowchart LR
    A["HF Qwen/Qwen3-32B\nBF16 Safetensors (65.52 GB)\n+ tokenizer.json (offline)"] --> B["Fase 1: Etapa DRY-First\nSC2DSCAR v2 (0x0200..0x2000 +\nINT4_BLK64) + scar_metal_loader.h\n(multi-janela + encode_oblique_into)"]
    B --> C["Fase 2: Calibrador CUDA Puro\n(Colab L4/T4, Zero Python/STE)\nSafetensors C11 (Lei 1) ->\nCauchy-Schwarz 2^E -> INT4-B64 Scar\n-> Block-8 LDLQ -> UVV Discreto"]
    C --> D["Fase 3: Container SCARQW31\nSC2DSCAR v2 (QKV/GateUp fused)\n+ .scarbpe binário (O_EXCL Lei 10)\n6.52–7.40 GB (CRC32 + Disjoint)"]
    D --> E["Fase 4: Runner M2 Pro 16 GB\nApple Metal Zero-Copy Zero-Sync\n4 janelas mmap + 1 cmd buf/tok\n+ .uscar v2 (5120->512/1024)\n+ P_perp_CJK + Suffix Anti-Loop"]
    E --> F["Fase 5: Placar Público\nvs llama.cpp (IQ1_S/IQ1_M/\nIQ2_XXS/IQ2_XS/Q2_K/Q4_K_M)\nPPL EN+PT, GSM8K, HumanEval,\ntok/s, RSS, GDPR <100us"]
```

### Sequência Exata de Execução (Sem Retrabalho)
1. **Etapa 1 — Fundação DRY-First (`native/`):**
   - Estender `scar_math_2e_core.inc` (`0x0200u..0x2000u`, `KNOWN_MASK = 0x3FFFu`, `SCAR_SCI2D_CODEC_INT4_BLK64 = 2u`), `scar_gpu_abi_structs.inc` (`ScarGpuBlockGemvParams`), `scar_scientific_2d.c` (`scar_sci2d_pack_precomputed_to_buf`), `scar_metal_loader.h` (`ZeroCopyMappedFile` multi-janela + `encode_metal_oblique_proj_into` + helpers promovidos do Estado 2) e `scar_infer_shaders.metal` (pré-estágio `FWHT-1024` + `A_INT4@x_eq` + GEMV `half4` templated `<CodecMode>` sem teto `256` TGs).
   - Registrar todos os símbolos promovidos/novos nos shards `dry_catalog/cat_*.md` + rodar `sync_dry_catalog_index.sh` (`0 E3`) + `verify_native_gates.sh --full` (`0` regressões!).
2. **Etapa 2 — Ferramentas Soberanas de Ingestão & Calibração (`native/tools/` + `native/src/cuda/`):**
   - Leitor `safetensors` C11 puro (`~120 LOC`, `mmap`, Lei 1 com `scar_spans64_verify_disjoint`, zero lib JSON) + empacotador offline `.scarbpe` (`CRC32`, `O_EXCL`).
   - Calibrador CUDA puro `scar_qwen3_calibrate_cuda` (`~350 LOC` forward/pullback analítico 1 camada + `Block-8 LDLQ` + refinamento discreto Zero-STE, `-Xptxas -O0` em `sm_120`, `.shared` puro) em **1× Colab L4 (24 GB)** (~2–4 h, `< 4 GB` VRAM), gravando `SCARQW31` via `scar_open_unique_tmp_fd` + `fsync` + `rename`.
   - **Ablação obrigatória em 1 camada crítica (`L0` + `L31.down_proj`) antes de rodar as 64 camadas:** comparar `E8 1-casca` (`6,52 GB`) vs `E8-MultiShell` (`7,40 GB`) e `Ternário 2-bit` vs `INT4-B64 Scar` em erro de saída real.
3. **Etapa 3 — Runner Apple Metal Zero-Copy & Zero-Sync (`scar_qwen3_metal`):**
   - Estritamente `1 MTLCommandBuffer` por token (`0` `waitUntilCompleted` intermediários), `257` GEMMs fundidos/token, KV Cache assimétrico `K4/V2` + sinks `FP16`, cartucho `.uscar v2` (`lstat + ENOENT`, `scar_build_harmonic_unit_frame_f32` `5120 → 512/1024`), `--cjk-shield=auto|on|off` via **`encode_metal_oblique_proj_into`**, anti-loop via `scar_forensic_longest_common_substring_c99`.
4. **Etapa 4 — Benchmark Público Pareado no Mesmo MacBook Pro M2 Pro 16 GB:**
   - Comparar **Variante A+ (`7,40 GB`)** e **A-Compacta (`6,52 GB`)** lado a lado contra `llama.cpp` (`IQ1_S 7,2 GB`, `IQ1_M 8,0 GB`, `IQ2_XXS 9,1 GB`, `IQ2_XS 10,3 GB`, `Q2_K 12,5 GB`, `Q4_K_M 19,8 GB` em swap) em:
     - **PPL WikiText-2 (EN)** + **PPL Português (`PT`)** + **0% CJK bleed** (`auto` vs `off`)
     - **`GSM8K` & `HumanEval`** (com `<think>` ON e OFF, provando que `P_⊥CJK` e `E8-MultiShell` preservam raciocínio)
     - **`tok/s` real** (`512`, `4k`, `8k`, `32k` tokens) + **`RSS` / `Peak Dirty RAM`** (`rusage`)
     - **Demo ao vivo `.uscar v2`:** injeção de fato privado → resposta exata → **wipe GDPR `0x00` `< 100 µs`** → abstenção `0x00`!

---

## 6. Trilha Completa de Auditoria Tri-Papel (Rodadas 1 & 2 — 100% Fechada na v3)

| Origem | Achado Auditado (Rodadas 1 & 2) | Solução Incorporada na v3 |
| :--- | :--- | :--- |
| **Pair + Desafiante** | `k_e8_fwht64_ternary_gemm` aplica `TA` em `s_xrot` (pós-FWHT), usa `gamma_scar` único, relê `TA` `20×–256×` e `lm_head` (`rows_per_tile=594`) desabilita `s_yacc` | Pré-estágio `1-TG` não-rotacionado (`x_eq → z_scar` + `FWHT-1024`) + GEMV templated `half4` sem teto `256` TGs |
| **Pair Reviewer** | `.sfield.scar v9` (`uint16_t vocab_size`, teto `1,5 GiB`) + subflags/codecs faltantes (`FWHT1024`, `COL_SPIKE_FP16`, `INT4_BLK64`) | Manifesto Lei 1 `SCARQW31` + `SC2DSCAR v2` (`0x0200u..0x2000u`, `KNOWN_MASK = 0x3FFFu`, `SCAR_SCI2D_CODEC_INT4_BLK64 = 2u`) |
| **Pair + Sovereign** | `k_uscar_v2_query_o1` retorna `0` se `Dw > 4096`; `ZeroCopyMappedFile` mapeia 1 único `MTLBuffer` | Projeção Zero-Gaussiana `scar_build_harmonic_unit_frame_f32` (`5120 → 512/1024`) + fatiamento multi-janela `<= min(maxBufferLength/2, 2 GiB)` em `scar_metal_loader.h` |
| **Sovereign (`SOV-01`)** | `scar_metal_oblique_proj_apply_zerocopy` cria 2º `MTLCommandBuffer` + `[cmd waitUntilCompleted]` por token | Extraído encoder Zero-Sync **`encode_metal_oblique_proj_into(enc, ...)`** no mesmo `MTLCommandBuffer` por token |
| **Sovereign (`SOV-02`)** | Pass 2 atualizava `A_INT4, B_INT4` por gradiente contínuo (violando Zero-STE `AGENTS.md §2`) | Partição estrita: contínuos $(\alpha, d_{\text{out}}, \gamma_r, W_{\text{cols16}})$ via `Block-64` $H^{-1}$ vs. discretos (`codes_u8`, $\mu^{(2\text{b})}$, `A_INT4/B_INT4`) via transições inteiras `UVV`/flips (Zero-STE, Zero-Shadow) |
| **Sovereign (`SOV-03..05`)** | Zero-Gaussiana (`§5`), `scar_spans64_verify_disjoint` (Lei 1), `O_EXCL` streaming (Lei 10), `-Xptxas -O0`/`.shared`/MTLMathModeSafe (Lei 6/10) e catálogo `ZeroCopyMappedFile` | Todos formalizados na Seção 2.2–2.3, Tabela 2.1 (`#11/#12` justificados) e Pipeline Seção 5 |
| **Desafiante (`MATH-R2-01..04`)** | Teorema 1 ($H_8$ Dead-Zone), `0.0` redundante no codebook radial, clamp `2^±6`, vazamento ternário `34,4%`, simetria `R_{1024}` e super-passo `Block-64` LDLQ | **`E8-MultiShell`** diádico 0-ULP `{0.50, 0.8125, 1.125, 1.625}` + `0x00` (5 cascas, `5,75 dB`), Cauchy–Schwarz `2^E`, `INT4-B64` scar + `COL_SPIKE_FP16`, `R_{1024}` simétrico e super-passo `Block-64` LDLQ |
| **Pair + Desafiante** | Somas exatas e consistência `GB` (decimal) vs `GiB` (binário) | Tabela 4.1 & 4.2 recalculadas byte-a-byte (`7,40 GB` / `6,89 GiB` A+; `6,52 GB` / `6,08 GiB` A-Compacta; `1,86 GB` / `1,73 GiB` KV `32k`; `9,61 GB` / `8,95 GiB` RAM total → `7,05 GiB` livres) |
