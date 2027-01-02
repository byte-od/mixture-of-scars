---
name: scar-native-engineering
description: >-
  Guia arquitetural e playbook mecânico anti-regressão da stack nativa soberana em `native/`
  (Mixture of Scars MoS, Scar-Cache SCache O(1), C99/C11 SIMD, Apple Metal/MSL Zero-Copy,
  NVIDIA CUDA 80GB C++20/PTX/WMMA, Gosset E8, UVV/ATLS, Cayley-Woodbury, PointScarFlow 3D
  e containers mmap `.scar v6`, `.sfield.scar v10 (SCARFD10)`, `.uscar v2`, `.scarshard`, `.stel`, `SZR6`).
  Use OBRIGATORIAMENTE antes de projetar, criar, editar, otimizar ou auditar qualquer arquivo em `native/`.
---

# Arquitetura & Engenharia Nativa Soberana (`native/`) — Guia Unificado

## 1. Divisão Soberana das 4 Camadas Nativas (`AGENTS.md §3`)

| Camada | Diretórios em `native/` | Papel Soberano |
| :--- | :--- | :--- |
| **1. `CUDA` (`core`/`codec`/`poc` + B2B)** | `src/core/cuda/scar_cuda_common.cuh`, `src/codec/cuda/scar_scientific_cuda.cu`, `src/ai/poc/cuda/scar_qw4_cuda.cu` (+ treino Titan B2B em `byte-od/scar_b2b`) | Treino `CUDA 80GB` (`@no_grad` analítico reversível) + inferência cristalizada (`scar_qw4_cuda.cu`) + gather/projeção científica (`2` `.cu` TUs no open-core + `scar_cuda_common.cuh`). |
| **2. `libscar_{codec,titan,qw4}_metal`** | `src/core/metal/`, `src/{codec,ai/titan,ai/poc}/metal/` | Inferência & Encode/Decode Zero-Copy em Apple Silicon em 3 dylibs + 3 `.metallib` via `MTLBuffer bytesNoCopy` (`1` `MTLCommandBuffer` Zero-Sync, `0-ULP` `uint64`, `scar_metal_load_library_domain`). |
| **3. `libscar_core` & `libscar_codec`** | `include/{core,codec}/`, `src/core/cpu/`, `src/codec/{cpu,physics}/` | `2^E` Sterbenz–Dekker, `Gosset E8` (`1.000 bpw`), `D4 VQ4`, containers `64B`+`CRC32`+`mmap` (`.scar v6`, `SC2DSCAR v1/v2/v3`, `SCARNDv1`, `.uscar v2`, `.stel`, `SZR6 v1/v2`), `ScarPhysicalSCacheO1`, `Behrens–Scharf`/`GoldenSlice` e `Physics Lab`. |
| **4. `libscar_titan` & `libscar_qw4`** | `include/ai/{titan,poc}/`, `src/ai/titan/{cpu,corpus}/`, `src/ai/poc/{cpu,serve}/`, `tools/{,codec,titan,poc}/` | `Titan` soberano (`.sfield.scar v10`, `.scarshard`, `PPMI-1.5`, promoção 7-eixos; `0` símbolos Titan em `core`/`codec`/`qw4`) isolado da PoC `Qwen4-35B-SCache` (`libscar_qw4`, `SCAR_ENABLE_V1=0` Full-ZC default + `G01..G10` `scar-qw4-infer --agent-gates` + `serve/scar_qw4_agent.c` fora das dylibs). |

---

## 2. Referências Sob Demanda (*Progressive Disclosure*)

Carregue **apenas** o manual relevante para o domínio em que está trabalhando:

| Quando precisar de... | Abra |
| :--- | :--- |
| Mapa dos **14 componentes**, pipeline `Titan`, **Touchpoint Map** e detalhes bit-a-bit das 10 Leis | [sovereign_components_and_pipeline.md](./references/sovereign_components_and_pipeline.md) |
| **Catálogo 3-Estados DRY** (índice + 17 shards *layer-pure* `core_*`/`codec_*`/`titan_*`/`poc_*`; obrigatório no Passo 0b) | [dry_symbol_catalog.md](./references/dry_symbol_catalog.md) |
| Contratos de memória/lifetimes `CUDA 80GB`, `SCache`/`WY`, `UVV`/`ATLS`, `HEAD_SCALARS`, Lei 6 IR e `Wave 5` | [contracts_and_lifetimes.md](./references/contracts_and_lifetimes.md) |
| `ScarCodec` (`.scar v6`, `SC2DSCAR`, `SCARNDv1`, `SZR6`), `Physics Lab`, build atômico Mach-O/POSIX e CI | [scientific_codec_build_and_ci.md](./references/scientific_codec_build_and_ci.md) |
| Execução, throughput, VRAM $\mathcal{O}(1)$ e encerramento (`colab stop`) em GPU Colab `CUDA 80GB` | [colab_cuda_80gb_runbook.md](./references/colab_cuda_80gb_runbook.md) |
| Papers científicos, figuras, tabelas e gate de 3 pareceristas (`paper_latex/`) | [scientific_publishing_gate.md](./references/scientific_publishing_gate.md) |

---

## 3. As 10 Leis Mecânicas Anti-Regressão (Resumo Executivo)

*(Detalhes completos e edge cases bit-a-bit em [sovereign_components_and_pipeline.md §4](./references/sovereign_components_and_pipeline.md) e [contracts_and_lifetimes.md](./references/contracts_and_lifetimes.md).)*

1. **Ordem de Validação `mmap`:** `magic/version` -> `hdr_crc32` -> alinhamento (`8B`/`64B`) e bounds sem overflow -> `scar_spans64_verify_disjoint` + unicidade/bijeção -> `r_eff` / `scar_ternary_matrix_validate_2bit` -> só então `slot_crc32` ou escrita.
2. **Zero Órgãos Mortos / Escalares Congelados:** todo parâmetro lido no forward ativo exige derivada analítica no backward, clamp `[lo, hi]` e teste permanente `abs(post - pre) > 0` + FD.
3. **Barreiras 100% Uniformes GPU & Ragged CSR:** zero `__syncthreads()`/`threadgroup_barrier` após `return`/`continue` dependente de thread; em batches esparsos, zerar exatamente `[0, total_P)`.
4. **Disciplina de Lifetimes `CUDA 80GB`:** consultar [contracts_and_lifetimes.md §2](./references/contracts_and_lifetimes.md) antes de reusar `d_seq_ws`, `d_scalars[0..135]` ou `d_prec_mats`.
5. **Geometria `Gosset E8` (`RMS == 1.000`), `UVV` Aninhado (`0.0-ULP`), `16:1` & `ATLS`:** nunca reescalar LUT E8 para `0.50`; manter `forward`/`bwd_x` no cristal aninhado (`d_vor = nullptr, r_fast = 0`), `scar_stage_op_gear` pura-fase, `ATLS` posto-a-posto e guarda `was_subunit`.
6. **Segurança GPU `sm_75..sm_120` Blackwell & Portabilidade:** zero arrays grandes em `.local` (`__shared__ <= 48 KiB`/CTA); `sm_120` em `-O3` com kernels cooperativos enxutos usando helpers `.shared` puros de `scar_cuda_common.cuh` (nunca passar `sd_red` por ponteiro genérico nem misturar `.shared`/`.global` — usar `template <bool UseSmem>`, auditado em LLVM IR no Gate 2); `#if SIZE_MAX < UINT64_MAX` para `uint64_t > SIZE_MAX`.
7. **Equilibração `2^E + FP16`, `elem_ref` Monotônico, `sNaN`/`-0.0` & Caudas Negativas $2^E$:** usar `scar_equilibrate_amax_2e_*`, `scar_core_unscale_bilateral_2e_f32` (`msl_unscale_bilateral_2e_f32`/`qw4_cu_unscale_row_2e_f32`), `scar_bilateral_rel_elem_ref_f64`, transporte inteiro `memcpy` em modos lossless/lossy estritos (`sNaN`/`-0.0f`), `hypot`-Welford, `scar_core_c1_exp_rate_f32` para caudas negativas e `scar_core_sat_inv_rms_2e_f32` (zero `rms_eps` ad-hoc).
8. **Alinhamento Estrito (`-fsanitize=alignment`):** zero cast desalinhado de `uint8_t*`/`float*` para `double*`/`uint64_t*`/structs; operar via `const uint8_t*`/`const void*` + `scar_ld_*`/`nd_ld_*`.
9. **Vocabulário Arbitrário & Readout Pós-Transformer:** suportar `V ∈ [2, 65535]`, deduplicar `Ghost-Jump` em `used_b[256]`; proibido `argmax` guloso/`Softmax`/`LayerNorm`/`RMSNorm`/`ReLU`/`GeLU`/`SiLU`/`RoPE`/`BPE` — apenas `Tsallis-1.5` + `Noble-8 QMC` 128-bit + abstenção `0x00`.
10. **IEEE-754, ARC Metal, Build/I/O Atômicos `O_EXCL` & Anti-OOM:** `-ffp-contract=off`, `-fno-fast-math` nas `.metallib`, `MTLMathModeSafe`, `__strong`+`@autoreleasepool`, `INSTALL_BIN_ATOMIC`/`cmake -E rename`, zero `O_TRUNC`/`fopen("w"|"a")` em `native/{include,src,tools}/`, `sched_yield()`, `else { err = 1; }`, **permissão explícita do usuário antes de rodar modelos locais pesados** + `/usr/bin/lockf -k /tmp/scar_mps_gpu.lock` no macOS.

---

## 4. Fluxo Obrigatório de Validação Antes da Entrega

0. **Passo 0 — Reuso Proprietário & DRY Profundo (`AGENTS.md §4`):**
   - Percorrer os 14 componentes / Operadores Unificados de Cicatriz e registrar reuso/omissões.
   - Consultar o shard *layer-pure* em [dry_symbol_catalog.md](./references/dry_symbol_catalog.md) (Estado 1: zero bypass; Estado 2 + `grep`: consolidar $\ge 2$ cópias **primeiro** na fonte única — precedência **DRY-First** — e atualizar o catálogo na mesma entrega).
1. **Pré-Validação C99 Local (`< 2s`):** validar novas equações em micro-harness C linkado contra `libscar_codec.dylib` e `libscar_core.dylib`.
2. **Testes Permanentes (Caminho Feliz + Adversarial):** `test_c99_phase0` (`55`), `test_scar_lean_native` (`7`), `test_metal_phase1` (`27`), `test_scar_scientific_adversarial` (`25`, `188.411` asserções) e suítes CUDA (`tests/poc/test_qw4_cuda.c` + overlay `byte-od/scar_b2b`). Zero structs mirror em `tests/`; testar `0-ULP` em buffers compressíveis; incluir validação *held-out* de sensibilidade ao observador vs. Holevo/Shannon quando aplicável.
3. **Gate Automatizado via `zsh`:** `zsh .agents/skills/scar-native-engineering/scripts/verify_native_gates.sh --quick` (ou `--full`) — valida `20` headers com `-I` estrito, `2/2` `.cu` `sm_80/89/120` Law-6 LLVM IR, isolamento fail-closed `SCAR_ENABLE_V1={0,1}` (`cmp -s 0.0-ULP` `V1=0 == V1=1` + `scar_qw4_agent_gates_selftest()` nas 4 passadas `{V1=0,1}×{SAN,-O3}`), DRY catalog drift + afinidade de camada dos 17 shards, ASan+UBSan+Alignment, Metal `-O3` e `Makefile.physics gates` (`16/16` SHA-256). (Nunca anexar `lldb` a binários `ASan` no macOS headless.)
4. **Gate Penta-Papel (`5/5`), Consolidação, `Axiom Specialist` & Gate Científico (`3/3`):**
   - `native/`: `5/5 VERDICT: CLEAN_ZERO_BUGS` -> consolidar em `native/ROADMAP.md`, `paper_latex/PAPER_ROADMAP.md` e `references/*.md` -> `Axiom Specialist` (`VERDICT: AXIOMS_CURRENT`) -> `git diff artifacts/` vazio -> respeitar `commit` vs `push` (e `colab stop` em sessões GPU).
   - `paper_latex/`: `3/3 VERDICT: CLEAN_ZERO_BUGS` conforme [scientific_publishing_gate.md](./references/scientific_publishing_gate.md).
