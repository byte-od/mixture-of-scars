---
name: scar-native-engineering
description: >-
  Guia arquitetural e playbook mecânico anti-regressão da stack nativa soberana em `native/`
  (Mixture of Scars MoS, Scar-Cache SCache O(1), C99/C11 SIMD, Apple Metal/MSL Zero-Copy,
  NVIDIA CUDA 80GB C++20/PTX/WMMA, Gosset E8, UVV/ATLS, Cayley-Woodbury, PointScarFlow 3D
  e containers mmap `.scar v6`, `.sfield.scar v9`, `.uscar v2`, `.scarshard`, `.stel`, `SZR6`).
  Use OBRIGATORIAMENTE antes de projetar, criar, editar, otimizar ou auditar qualquer arquivo em `native/`.
---

# Arquitetura & Engenharia Nativa Soberana (`native/`) — Guia Unificado

## 1. Divisão Soberana das 4 Camadas Nativas (`AGENTS.md §3`)

| Camada | Diretórios em `native/` | Papel Soberano |
| :--- | :--- | :--- |
| **1. `libscar_titan_cuda`** | `src/cuda/` (`*.cu`, `scar_cuda_common.cuh`) | **Treino 100% em `NVIDIA CUDA 80GB` (`@no_grad` analítico reversível)** + inferência `CUDA` cristalizada + gather/projeção científica (`scar_scientific_cuda.cu`, `8` `.cu` TUs: auto-crescimento `Scar Lean -> Titan`, `UVV(8,16)`, cura `ATLS`, `RRR -> .uscar v2`, `Frontier Scouts`). |
| **2. `libscar_metal_infer`** | `src/metal/` (`scar_infer_shaders.metal`, `scar_metal_loader.h`, `scar_metal_infer.mm`, `scar_scientific_metal.mm`) | **Inferência Gigante & Encode/Decode 2D/3D/SZR6 Zero-Copy em Apple Silicon (`Apple Metal`)** via `MTLBuffer bytesNoCopy` direto sobre `.sfield.scar v9`, `.uscar v2`, `SC2DSCAR v2`, `SCARNDv1` e `SZR6 v2` (`< 1.5 GiB`, tiling 2D + `half4` E8 SRAM, `1` `MTLCommandBuffer` Zero-Sync + `0-ULP` `uint64`, carregador AOT `.metallib` único). |
| **3. `libscar_codec`** | `src/c99/`, `src/physics/`, `include/`, `tools/` | Aritmética IEEE-754 `2^E` de Sterbenz–Dekker, cristal `Gosset E8` (`1.000 bpw`), `D4 VQ4` simétrico, containers `64B-aligned` + `CRC32` + `mmap` (`.scar v6` `SC2DSCAR v1/v2/v3`, `SCARNDv1`, `.sfield.scar v9`, `.uscar v2`, `.stel`, `SZR6 v1/v2`), `ScarPhysicalSCacheO1`, `Behrens–Scharf`/`GoldenSlice`, `Physics Lab` zero-dep (`scar-physics-bench`), promoção 7-eixos e validador C99. |
| **4. `libscar_corpus`** | `src/corpus/` (`scar_corpus_ppmi.c`) | Empacotador/amostrador `mmap` `.scarshard` (`2K..32K+` bytes UTF-8), semente espectral bipartida `PPMI-1.5` (`Jacobi-SVD` sem `log()`) e autômato de sufixos linear $\mathcal{O}(N)$. |

> **Postura Soberana:** Zero dependências de Python, PyTorch, NumPy, JSON ou Pickle; zero exigência de paridade FMA bit-a-bit entre CPU, GPU CUDA e Apple Metal; **avaliação prévia obrigatória no planejamento E na execução (Passo 0)** tanto do arsenal proprietário (`AGENTS.md §4.1–§4.2`, 14 componentes canônicos + Operadores Unificados de Cicatriz) quanto de **DRY Profundo (o que já está abstraído + o que ainda está implementado à mão)** com **precedência estrita DRY-First** (extrair/estender/blindar a primitiva compartilhada **antes** de implementar ou corrigir consumidores — sempre constantes *compile-time* e helpers *inline*, zero variáveis globais mutáveis em VRAM); e avaliação *held-out* 100% canônica em `native/` (`AGENTS.md §4.3`).

---

## 2. Pipeline Físico End-to-End (Zero-Tokenizador, Zero-Autograd, $\mathcal{O}(1)$ Memória)

1. **`ByteShockFrontEnd` + Sensor Reflexo `Tsallis-1.5` + Compactação `CSR` `F2` (`T -> T_pulsos`):**
   - Bytes UTF-8 brutos alimentam ondas esféricas multi-escala (`lags = {0,1,2,3,5,8,13}` ponderados por `HEAD_SCALARS[6..12]`), harmônicos de repetição (`rep1..rep3`) e `morpheme_span` mascarado por delimitadores (`% V` na indexação de polos para qualquer `vocab_size`).
   - O sensor reflexo (`REFLEX_POLES`, temperatura `HEAD_SCALARS[5]`) calcula surpresa causal esparsa via `Tsallis-1.5` (`Entmax-1.5`) sobre cossenos matriciais Tiled/`WMMA` (`0` `atomicAdd` nos gradientes `[V, d_form]`), fechada por filtro FIR (`0.80`) e particionada fisicamente via prefix-sum `CSR` em pulsos conceituais compactados `[T_pulsos, D]`.
   - `GoldenSlice` obrigatório (`SCAR_LID_GOLDEN_U_LANG`, `[8, d_world]`): projeta $h_w \leftarrow \text{unit}_{2^E}(h_w - U_{\text{lang}}^T U_{\text{lang}} h_w)$, separando ortogonalmente idioma superficial e memória semântica.

2. **Barramento Associativo `SCache` Estritamente $\mathcal{O}(1)$ (`ScarBusStateO1`, `delta_bytes == 0`):**
   - `BUS_QKV_E8` gera `(q, k, v, beta)`, limpos pelo projetor oblíquo de `Behrens–Scharf` (`SCAR_LID_BEHRENS_SCHARF`) e ligados causalmente a `k_prev`.
   - **`Chunkwise WY` em SRAM Cooperativa Estritamente $\mathcal{O}(1)$ (`0` Fita $\mathcal{O}(T/C)$):** varre `w_fast [B, G, d_sub, d_key]` em arena fixa (`ScarBusStateO1` + `d_wy_ckpt` de `12` slots), invertendo `L_m -> L_m^{-1}` (`diag == 1.0f`) *in-place* em SRAM (`<= 45 KiB < 48 KiB`), com cache $\mathcal{O}(1)$ `g_u_ext` para `d_sub > 64 || d_key > 64`, combinado com `SlidingRing`, `BiorthogonalDualWheel`, consulta $\mathcal{O}(1)$ a `.uscar v2` e `Tri-Compass`, fechando com $v / \sqrt{1 + \|v\|_2^2}$.
   - **Drenagem `RRR` / `.uscar v2` 100% Zero-Sync em Device:** `d_total_minted` e `d_any_tr` (`d_gate_nonzero`) curto-circuitam `cuda_uscar_query_o1` e `cuda_uscar_route_e8_top_buckets` diretamente na GPU, com apagamento cirúrgico GDPR `0x00` `< 1 ms`.

3. **Escalonamento `Gate G0 / S1 / S2`, Fluxo Simplético `Cayley–Woodbury` & `MoS` Agrupado `2-bit`:**
   - Pulsos com `surprise < s1_g0_theta` seguem `Gate G0` (`0` GEMMs de macro-ciclo); `S1` executa `m = 0`; `S2` executa `m = 0 .. num_cycles - 1` via despacho indireto na GPU.
   - Cada macro-ciclo compõe geradores base `Gosset E8 + 2-bit Ternary` (`2-Slice FP16 Dekker-WMMA` `m16n16k16` + equilibração `2^E`) com os `top_k` especialistas ativos `MoS` (grid multi-CTA com calota $C^1$ e `0.0` vazamento fora do cone) e aplica integração simplética ortogonal na hipersfera via complemento de Schur `2x2` + tiling de Strang (`r_tile <= 16`, inversão exata ciclo-a-ciclo em $\mathcal{O}(1)$ memória em $M$).

4. **Readout `SphericalCapSimplexHead` Zero-Atomic, `cap_gain` (`m_8`), Vácuo `0x00` & `Ghost-Jump`:**
   - Combina âncoras de forma, mundo e bus (`HEAD_SCALARS[0..2]`) e seus pullbacks via GEMMs Tiled/`WMMA` (`0` `atomicAdd` em `d_grad_out_{form,world,bus}`), modula $T_{\text{eff}} = T_0 / (1 + \text{clamp}(\text{cap\_gain}, 0, 4) / (1 + 6 m_8))$, projeta probabilidades esparsas via `Tsallis-1.5`, abstém em `0x00` abaixo de `vacuum_kappa`, e executa sondagem `VirtualGhostJumpDelta` em `d_key` real sem mutar `ScarBusStateO1`.

5. **Síntese Geométrica Opcional `PointScarFlow 3D`:**
   - Quando `enable_point_3d != 0`, transporta pontos da esfera de Fibonacci $S^2$ condicionados por `z_world` via `POINT3D_POLES` (`dirs3 [16, 3]` fixo; polos `[16, dw]` treinam sob `V1`) + `POINT3D_VEL_E8` + cicatrizes `TA/TB` em `<= 4 MiB` de workspace disjunto.

6. **Plasticidade Isométrica de Cristal Aninhado `UVV(8,16) <-> UVV(4,0) <-> L8` (`0.0-ULP`), `ATLS` & `Noble-8 QMC`:**
   - `forward` e `bwd_x` em `ScarTitanCudaEngine` avaliam exclusivamente o cristal alvo `(d_codes_u8, d_ta_2bit, d_tb_2bit, d_tau_gamma)` (`d_vor = nullptr, vernier_bits = 0, r_fast = 0`), garantindo `max_abs_diff == 0.0f` e `logit_cos == 1.0000000` em trocas de marcha (`scar_stage_op_gear` pura fase) e em `anneal_and_export_v9` (`scar_flush_op_crystal` não-destrutivo).
   - `ATLS` deflaciona posto-a-posto em *streaming* (`0` matrizes `[O, I]`, inclusive com `ap_f16` vivo quando `r_s == 0`) e `--cosine-lr` (`--lr-min-scale`) resfria o dither determinístico `Noble-8 QMC` (`100%` Zero-Gaussiano).

---

## 3. Matriz de Propagação Cruzada por Domínio (`Touchpoint Map`)

Nunca altere uma constante, escalar, descritor ou contrato em apenas um arquivo. Antes de editar código, consulte o manual de domínio correspondente em `references/` e atualize **todos** os pontos acoplados na mesma entrega:

| Domínio Arquitetural | Pontos Obrigatórios de Atualização Simultânea | Manual de Referência |
| :--- | :--- | :--- |
| **`HEAD_SCALARS[0..15]`, Vocabulário `V ∈ [2, 65535]` & Ranks Livres (`r_s % 4 != 0`, `r_tot > 16`)** | `include/scar_model_layout.h` -> seed em `src/c99/scar_container.c` -> forward/`Ghost-Jump` (`% V`, `used_b[256]`, `o_logits`/`o_muon_wrk`, máscara de cauda `(r_s + 3) >> 2`, Strang `r_tile <= 16`) em `scar_engine_cpu.c`, `scar_infer_shaders.metal`, `uvv_titan_engine.cu`, `frontend_f2_scouts.cu` e `cayley_mos_grouped.cu` -> adjunto analítico + clamp em `uvv_titan_engine.cu` e `scar_lean_cpu.c`. | [contracts_and_lifetimes.md](./references/contracts_and_lifetimes.md) (`§§1–2`) |
| **Containers do Motor (`.sfield.scar v9`, `.uscar v2`, `.scarshard`, `.stel` & `ScarGhostArenaHeader` 10-Spans)** | `include/scar_{containers,model_layout,operator_core,codec_internal}.h` -> `src/c99/{scar_operator_core,scar_container,scar_uscar_v2}.c` (`scar_sfield_v9_is_primary_e8_lid`, `scar_ternary_matrix_validate_2bit`, `scar_ghost_arena_verify_header` 10 spans, `0` structs mirror em `tests/`) -> `scar_engine_cpu.c`, `scar_metal_infer.mm`, `uvv_titan_engine.cu`, `scache_uscar_rrr.cu` e `scar_cli.c`. | [contracts_and_lifetimes.md](./references/contracts_and_lifetimes.md) (`§3`) |
| **`SCache` $\mathcal{O}(1)$ (`ScarBusArenaLayout`), `Chunkwise WY` SRAM, `RRR` Zero-Sync & `Ghost-Jump` `d_key`** | `include/scar_{api,operator_core}.h`, `src/c99/{scar_operator_core,scar_engine_cpu}.c`, `src/cuda/{scar_cuda_common.cuh,scache_uscar_rrr.cu,e8_substrate.cu,uvv_titan_engine.cu}` (`g_u_ext`, `s_bio_y[64*16]`, `d_total_minted`/`d_gate_nonzero`, `has_kp` pós-barreira, stride `df != dw`) e `src/metal/{scar_infer_shaders.metal,scar_metal_infer.mm}`. | [contracts_and_lifetimes.md](./references/contracts_and_lifetimes.md) (`§§3, 5`) |
| **Plasticidade `UVV(8,16)` (`0.0-ULP`), `ATLS`, Promoção 7-Eixos, Aceleração `M5.2–Wave 4` (`Dekker-WMMA`) & Invariantes Matemáticos `Wave 5` (`DAZ-CLZ`, `Noble-8 128b`, `WY`, `Cayley`, `m_8`, `MoS`, `V1`, `PPMI-1.5`)** | `include/scar_{api,operator_core,math_2e_core.inc,math_2e}.h`, `src/c99/{scar_container,scar_lean_cpu}.c`, `src/corpus/scar_corpus_ppmi.c`, `src/cuda/{scar_cuda_common.cuh,e8_substrate.cu,frontend_f2_scouts.cu,cayley_mos_grouped.cu,scache_uscar_rrr.cu,uvv_titan_engine.cu,scar_train_main.cu}`, `src/metal/scar_infer_shaders.metal`, `tools/scar_expand_isometric.c` e `src/cli/scar_lean_main.c`. | [contracts_and_lifetimes.md](./references/contracts_and_lifetimes.md) (`§§2, 4, 6, 9`) |
| **Avaliação Canônica `Tsallis-1.5` $L_{\text{FY}}$, Exportação Dual `best`+`final` + `.best.uscar`, Escrita Atômica `O_EXCL` & Anti-Aliasing POSIX 128-Hop** | `include/scar_{math_2e,api,model_layout,cli_args,codec_internal}.h` (`scar_cli_derive_best_{sfield,uscar}_path`, `scar_open_unique_tmp_fd`, `scar_write_buffer_atomic`), `src/c99/{scar_container,scar_engine_cpu}.c` (`scar_paths_may_alias` 128 saltos + `lstat` fail-closed, `scar_copy_file_atomic`), `src/metal/scar_metal_infer.mm` (`@autoreleasepool` + `__strong`), `src/cuda/{uvv_titan_engine,scar_train_main}.cu` e `src/cli/scar_lean_main.c` (`ckpt_every >= 10`, `lstat+ENOENT`, `loss_tsallis_cap >= 0.0f`). | [contracts_and_lifetimes.md](./references/contracts_and_lifetimes.md) (`§7`) |
| **Scientific `ScarCodec` (`.scar v6` 1D / `SC2DSCAR v1/v2/v3`, `SCARNDv1`, `SZR6 v1/v2`, `ScarScratchArena` & `scar-cli`)** | `include/scar_{math_2e_core.inc,containers,operator_core,scientific_codec,codec_internal,cli_args}.h` (`scar_equilibrate_amax_2e_f64_f16`, `scar_bilateral_rel_elem_ref_f64`), `src/c99/{scar_codec_simd,scar_operator_core,scar_container,scar_zarr3_codec,scar_scientific_2d,scar_scientific_nd_zarr}.c`, `src/metal/{scar_infer_shaders.metal,scar_scientific_metal.mm}`, `src/cuda/scar_scientific_cuda.cu` e `src/cli/scar_cli.c`. | [scientific_codec_build_and_ci.md](./references/scientific_codec_build_and_ci.md) (`§§1–3, 5`) |
| **`ScarPhysicalSCacheO1` (`hypot`-Welford, Recall $2^E$, `Behrens–Scharf`) & `Physics Lab`** | `include/scar_{scientific_codec,physics_lab}.h`, `src/c99/{scar_scientific_scache_proj,scar_codec_simd,scar_uscar_v2}.c`, `src/physics/scar_{deflate_sha256,physics_io,physics_dsp_synth}.c`, `tools/scar_physics_bench.c` (`getpid()`, zero JSON) e `tests/test_scar_scientific_adversarial.c`. | [scientific_codec_build_and_ci.md](./references/scientific_codec_build_and_ci.md) (`§4`) |
| **Build Atômico Mach-O/POSIX, `scar_metal_loader.h` AOT, CI Soberano & Colab `CUDA 80GB`** | `src/metal/{scar_metal_loader.h,scar_metal_infer.mm,scar_scientific_metal.mm}` (`scar_metal_is_available`), `Makefile` (`INSTALL_BIN_ATOMIC`, `metal:`/`cuda:` desacoplados), `CMakeLists.txt` (`cmake -E rename`), `Makefile.physics`, `.github/workflows/native_ci.yml`, `verify_native_gates.sh`, `colab/Scar_Lean_Train_Colab_80GB.ipynb` e `scripts/run_colab_cuda_job.py`. | [scientific_codec_build_and_ci.md](./references/scientific_codec_build_and_ci.md) (`§6`) & [colab_cuda_80gb_runbook.md](./references/colab_cuda_80gb_runbook.md) |
| **Papers Científicos, Figuras, Tabelas & Pacotes de Reprodutibilidade (`paper_latex/`)** | `paper_latex/<paper>/{main.tex,references.bib,figures/*.pdf,reproducibility/*}` (estritamente fora de `native/`), metadados (`README.md`, `CITATION.cff`) e manifestos SHA-256. | [scientific_publishing_gate.md](./references/scientific_publishing_gate.md) |

---

## 4. As 10 Leis Mecânicas Anti-Regressão

1. **Ordem Inviolável de Validação em Containers `mmap` Não-Confiáveis:**
   Valide sempre nesta ordem estrita antes de ler payloads, calcular `slot_crc32` ou mutar bytes:
   `magic/version` -> `hdr_crc32` -> alinhamento (`8B`/`64B`) e limites sem overflow (`len <= file_len - off`, offsets `<= UINT32_MAX` em `.scar v6`) -> **disjunção global de intervalos (`scar_spans64_verify_disjoint`) + unicidade de `layer_id != 0` / bijeção `(bucket_id, local_slot) <-> slot_meta_ids`** -> validação de `1 <= r_eff <= max_rank` / `scar_ternary_matrix_validate_2bit` -> *só então* `slot_crc32` ou escrita com `CRC32` incremental $\text{GF}(2)$.

2. **Proibição de Órgãos Mortos ou Escalares Congelados:**
   Todo escalar/parâmetro lido no `forward` DEVE ter derivada analítica exata acumulada no backward (`@no_grad`), limites explícitos `[lo, hi]` no atualizador e teste permanente comprovando `abs(param_post - param_pre) > 0` + verificação por diferenças finitas (`FD`).

3. **Barreiras 100% Uniformes em GPU (`CUDA` & `Metal MSL`) e Ragged CSR:**
   Jamais coloque `__syncthreads()` ou `threadgroup_barrier` após `return`/`continue` dependente de `tid < V` ou `p0 < p1`. Em batches esparsos (`total_P == 0`, `total_P < B` ou `total_P % B != 0`), zere explicitamente as linhas válidas sem tocar fora de `[0, total_P)`.

4. **Disciplina de Vida Útil no Workspace `CUDA 80GB` (`d_seq_ws` e `accum->d_scalars`):**
   Verifique na Seção 2 de [contracts_and_lifetimes.md](./references/contracts_and_lifetimes.md) quais fatias de `d_seq_ws` e de `accum->d_scalars[0..63]` permanecem vivas entre estágios e nunca reutilize uma fatia viva como scratch intermediário.

5. **Geometria Exata da Casca `Gosset E8` (`RMS == 1.000`), Cristal Aninhado `UVV` (`0.0-ULP`), Envelope `16:1` & `ATLS`:**
   - A LUT canônica `scar_build_canonical_e8_lut256` tem $\|u\|_2^2 = 8.0$ ($\text{RMS} = \mathbf{1.000}$, casca $H_8$ com $\text{RMS} = 1.500$). Jamais reescale pesos para `0.50`; a salvaguarda radial `alpha <= 1.0f` mede apenas blocos-8 não-vácuo (`blk8_sq > 1e-10`) e dispara somente se `rms_act > 1.15` com `r_fast > 0`.
   - Em `ScarTitanCudaEngine`, mantenha `forward`/`bwd_x` no cristal aninhado (`d_vor = nullptr, vernier_bits = 0, r_fast = 0`), `scar_stage_op_gear` pura-fase (`codes_arg = nullptr`, `0.0-ULP`), `scar_flush_op_crystal` não-destrutivo, envelope homotético `16:1` (`[-128, +112]` em `8-bit`), atualização ternária `2-bit` em todas as marchas `{0, 4, 8}`, deflação `ATLS` posto-a-posto, transições `E8` sobre `w_base_target` não-clampado com guarda anti-explosão `was_subunit = (w0_sq < 0.25)` (`e8_substrate.cu`) e ciclos colineares `tb_bot = -tb_top, gamma_scar = 0.0f` ([contracts_and_lifetimes.md §4](./references/contracts_and_lifetimes.md)).

6. **Segurança de Arquitetura GPU (`sm_75..sm_120` Blackwell / `CUDA 13.0 ptxas`) e Portabilidade 32/64-bit:**
   - **Zero Matrizes em Stack `.local`:** Use uniões `__shared__` (`<= 48 KiB`/CTA) em vez de arrays grandes por thread e configure `cudaLimitStackSize >= 16384` limpando `cudaGetLastError()`.
   - **Anti-Corrupção SASS em `ptxas 13.0` `sm_120`, Dispatch Estático SMEM & Regras `WMMA` (`sm_70..sm_120`):** Passe sempre **`-Xptxas -O0` após `-O3`** quando `120` estiver em `CUDA_ARCH_FLAGS` / `CMAKE_CUDA_ARCHITECTURES`, use os helpers cooperativos em `.shared` puro (`scar_dev_coop128_reduce_{sum,amax}_f64`, `scar_dev_coop128_mgs2_row_orthonormalize_f32` em `scar_cuda_common.cuh` — **nunca** passe `sd_red` por ponteiro genérico nem misture ponteiros `.shared` e `.global` em runtime; especialize com **`template <bool UseSmem>`** / **`<bool WriteOut>`** — e nunca use `__restrict__` em ponteiros com aliasing de linhas), e `#pragma unroll 1` em laços com `__syncthreads()`. A Lei 6 é verificada de forma *compiler-exact* em LLVM IR no Gate 2/5 (`verify_cuda_law6_ir`, ver [contracts_and_lifetimes.md §8](./references/contracts_and_lifetimes.md)). Em todo kernel `nvcuda::wmma`, mantenha operações 100% warp-uniformes, strides alinhados a `16B` e equilibração `2^E` em `[-2, +2]` antes do split `2-Slice FP16 Dekker`. Consulte [colab_cuda_80gb_runbook.md](./references/colab_cuda_80gb_runbook.md) (`Seção 6` para throughput esperado, VRAM $\mathcal{O}(1)$ e curva de convergência) e [run_colab_cuda_job.py](./scripts/run_colab_cuda_job.py).
   - **Portabilidade GCC `-Wtype-limits`:** Envolva comparações `uint64_t > SIZE_MAX` em `#if SIZE_MAX < UINT64_MAX`.

7. **Equilibração `FP64` `2^E + FP16` (`[-300, +130]` / `FP32` `[-126, +127]`), `elem_ref` Monotônico, `NaN`/`sNaN`/`-0.0` Lossless & Lossy, `hypot`-Welford & Sentinela G0:**
   - Nunca normalize múltiplos slots por um único `amax` global (use `2^E` por slot / Gram unitária).
   - No Ruiz bilateral, use `scar_equilibrate_amax_2e_f64_f16` (`exp2 ∈ [-300, +130]`, teto monotônico `m_f16 = 0x3FFFu` em `e_exp == 130`), `scar_equilibrate_amax_2e_f16` (carry RNE `0x4000u -> 0x3C00u, ++e_exp` e teto finito monotônico `0x3FFFu` em `e_exp == 127`), soma inteira de expoentes `tot_e = re + ce` (`FP64` em C11/CUDA; split 3-partes FTZ-immune em Metal MSL), `scar_sci2d_config_validate_tolerances` (rejeitando `NaN`/`Inf`/`< 0` antes de `numel <= 32`) e `scar_bilateral_rel_elem_ref_f64` estritamente monotônico em todos os codecs 2D/ND (`0 < r < 1 -> max(|x|, 2^-149)`, `r >= 1 -> max(base_ref, |x|)`; 1D `.scar v6` mantém referência relativa ao intervalo `amax`).
   - Em modos `0-ULP` lossless **e** lossy com tolerância (`max_rel_err < 1.0f`/`abs_tolerance > 0`), transporte payloads exclusivamente como inteiros `uint32_t`/`uint64_t` via `memcpy` (jamais via `float -> double -> float` ou `double` local, que silenciam `sNaN`), preserve `-0.0f` mesmo com `preserve_exact_zeros == 0`, honre `exact_lossless || cfg.exact_lossless` em `SZR6 v2` e valide `SCAR_SCI2D_SUBFLAG_RAW_BYPASS` em `SC2DSCAR v2`; nos caminhos matriciais/treino, sanitize `NaN -> +0.0f` e `±Inf -> ±FLT_MAX`. Use `hypot`-Welford/EWMA e reserve `SCAR_SCI2D_G0_SCALE_SENTINEL = -1.0f` para Gate G0 puro (`+0.0f` preserva cicatriz ativa).

8. **Segurança Estrita de Alinhamento (`UBSan -fsanitize=alignment`):**
   Nunca converta ponteiros `uint8_t*` ou arenas `float*` (`4B`) para `double*`/`uint64_t*`/structs desalinhadas, nem passe ponteiro tipado desalinhado (`const float*`) a `memcpy`; opere sempre sobre `const uint8_t*` / `const void*` via helpers `memcpy` (`scar_ld_*`/`nd_ld_*`).

9. **Vocabulário Arbitrário e `Ghost-Jump` Seguro:**
   Exija `gj->d_world == cfg.d_world`, valide `ScarGhostArenaHeader` (10 spans), suporte `V ∈ [2, 65535]` e deduplique os bytes iniciais especulativos sobre `scar_vocab_token_to_nonvac_byte(v)` (`used_b[256]`), nunca apenas sobre o índice `v`.

10. **Integridade IEEE-754, ARC Metal, Build/I/O Atômicos `O_EXCL`, CLI Fail-Closed & Invariantes Soberanas $\mathcal{O}(1)$:**
    Preserve `-ffp-contract=off` em C/C++/ObjC++, `-fno-fast-math $(INCLUDES)` em `scar.metallib`, `MTLMathModeSafe` no JIT Metal, `__strong id<MTLBuffer>*` + `@autoreleasepool` local em `[MTLBuffer contents]`, executáveis em *inode* novo (`INSTALL_BIN_ATOMIC` / `cmake -E rename`, `add_dependencies` em `CMakeLists.txt` para todo teste que invoque CLIs via `system()`), **zero** `O_TRUNC` ou `fopen(..., "w"|"a")` em `native/{include,src,tools}/` (use `scar_write_buffer_atomic` / `scar_open_unique_tmp_fd` + `fsync` + `rename` e exija `lstat + errno == ENOENT` antes de auto-criar containers), `sched_yield()` em spin-waits, `else { err = 1; }` em CLIs, `/usr/bin/lockf -k /tmp/scar_mps_gpu.lock` no macOS, `SCache` e `Chunkwise WY` $\mathcal{O}(1)$ (`delta_bytes == 0`), `GoldenSlice` obrigatório, `PointScarFlow 3D` opcional, Zero-Sync GPU (`ckpt_every >= 10`), Zero-Autograd e Zero-Gaussianas desde $T = 0$.

---

## 5. Fluxo Obrigatório de Validação Antes da Entrega

0. **Auditoria de Reuso Proprietário & DRY Profundo Obrigatório (`Passo 0` — Planejamento e Execução):**
   - **0a. Reuso Máximo do Arsenal Proprietário (`AGENTS.md §4.1–§4.2`):** Antes de planejar ou codificar — e antes de concluir — percorra os 14 componentes canônicos e os Operadores Unificados de Cicatriz, registrando quais primitivas existentes são aplicadas e justificando qualquer omissão técnica.
   - **0b. Inventário Duplo de DRY Profundo (Já Abstraído + Ainda Feito à Mão):** Antes de editar **qualquer** arquivo em `native/`, execute duas checagens obrigatórias:
     1. **Já abstraído (Zero Bypass):** consulte obrigatoriamente o **Catálogo 3-Estados de Símbolos DRY** em [dry_symbol_catalog.md](./references/dry_symbol_catalog.md) (**Estado 1 — Canônico Compartilhado**) e reutilize o que já existe na camada canônica (`scar_math_2e_core.inc`, `scar_math_2e.h`, `scar_model_layout.h`, `scar_gpu_abi_structs.inc`, `scar_operator_core.h/.c`, `scar_codec_internal.h`, `scar_containers.h`, `scar_cli_args.h`, `scar_cuda_common.cuh`, `scar_metal_loader.h`, `scar_infer_shaders.metal`, `tests/scar_test_common.h`). Jamais contorne uma abstração existente escrevendo versão manual local.
     2. **Ainda feito à mão (Consolidação Anti-Dissincronia):** consulte o **Estado 2 (`1×`)** de [dry_symbol_catalog.md](./references/dry_symbol_catalog.md) e faça `grep` no domínio tocado por constantes mágicas, limiares de normalização/clamp, structs ABI GPU espelhados, arrays/tabelas locais, reduções `sd_red`, solvers, validadores ou blocos copiados entre `C99`, `Metal MSL`, `CUDA`, `CLI` e `Tests`. Se existirem $\ge 2$ cópias (inclusive pré-existentes ou promoção de item `1×`), **abstraia primeiro** para a fonte única (*compile-time* `#define`/`constexpr` + funções *inline* sem estado, zero variáveis globais mutáveis em VRAM), migre todas as cópias do domínio tocado e atualize [dry_symbol_catalog.md](./references/dry_symbol_catalog.md) na mesma entrega.
   - **0c. Ordem Inviolável DRY-First (Fundação Compartilhada $\to$ Consumidores):** Sempre extraia, estenda e blinde **primeiro** a fonte única (`include/scar_math_2e_core.inc`, `include/scar_math_2e.h`, `include/scar_model_layout.h`, `include/scar_operator_core.h` / `src/c99/scar_operator_core.c`, `include/scar_codec_internal.h` / `src/c99/scar_codec_simd.c`, `include/scar_cli_args.h`, `src/metal/{scar_metal_loader.h,scar_infer_shaders.metal}`, `src/cuda/scar_cuda_common.cuh`) e **só depois** conecte os consumidores — nunca corrija apenas 1 cópia deixando as demais divergindo.

1. **Pré-Validação Matemática C99 Local (`< 2s`):**
   Antes de enviar mudanças matemáticas (`UVV`, `ATLS`, `Gosset E8`, `Cayley`, `Tsallis-1.5`) para ciclos longos em GPU remota, valide a equação em um micro-harness C linkado contra `native/build/libscar_codec.dylib`.

2. **Testes Permanentes & Avaliação Canônica (`AGENTS.md §4.3`):**
   Adicione testes cobrindo caminho feliz **e** entradas adversariais em `tests/test_c99_phase0.c` (`19` gates), `tests/test_scar_lean_native.c` (`7` gates), `tests/test_metal_phase1.mm` (`20` gates), `tests/test_scar_scientific_adversarial.c` (`20` gates, `47.154` asserções determinísticas) e `tests/test_titan_cuda.cu` (`Gates 1–11.13`, `memcheck` & `racecheck`):
   - Todo teste `0-ULP` lossless **e** lossy estrito (`-NaN`, `qNaN`/`sNaN`, `±Inf`, `-0.0f`, subnormais) DEVE exercitar buffers **compressíveis** (onde `RAW_BYPASS` **não** é ativado) além de buffers incompressíveis.
   - Instancie sempre os structs canônicos de `native/include/` (`ScarGhostArenaHeader`, `ScarSFieldHeaderV9`, etc.) — **zero** structs mirror locais em `tests/` — e limpe todos os temporários (`getpid()`, `.best.sfield.scar`, `.best.uscar`).
   - Toda avaliação *held-out* usa `L_FY` `Tsallis-1.5` canônica exata, `SCache` $\mathcal{O}(1)$ (`delta_bytes == 0`), abstenção `0x00`, telemetria `G0/S1/S2`/`.uscar v2` e `Ghost-Jump` + `Suffix Automaton LCS` $\mathcal{O}(N)$.

3. **Gate Automatizado via `zsh`:**
   Execute sempre com `zsh` (`zsh .agents/skills/scar-native-engineering/scripts/verify_native_gates.sh --quick` ou `--full`, cobrindo `11/11` headers em Darwin (`9` em `include/*.h` + `tests/scar_test_common.h` + `src/metal/scar_metal_loader.h`), `8/8` `.cu` nas 3 arquiteturas **`sm_80`, `sm_89` e `sm_120`** + **verificador compiler-exact LLVM IR da Lei 6**, auditoria estática + anti-mirror + **verificação automática fail-closed de deriva, duplicatas e uso mínimo de Estado 1 (`>= 3` ocorrências ativas) do [dry_symbol_catalog.md](./references/dry_symbol_catalog.md)**, `ASan+UBSan+Alignment` + `Metal -O3` + `scar-physics-bench`, e `make -C native -f Makefile.physics gates` para os `16/16` arquivos SHA-256; no macOS headless nunca anexe `lldb` a binários `ASan`):
   [verify_native_gates.sh](./scripts/verify_native_gates.sh)

4. **Gate Tri-Papel (`3/3`) & Gate Científico dos 3 Pareceristas (`3/3`):**
   - Para código em `native/`: obtenha **`3/3 VERDICT: CLEAN_ZERO_BUGS`** (`Pair Reviewer`, `Adversarial Challenger` e `Sovereign Auditor`, `AGENTS.md §6`), verifique `git diff artifacts/` vazio, respeite estritamente `commit` vs `commit e push`, e em sessões Colab GPU consulte [colab_cuda_80gb_runbook.md](./references/colab_cuda_80gb_runbook.md) (`Seção 6` para throughput/VRAM/convergência) desligando a VM imediatamente (`colab stop`, `0` sessões ativas, `\$0.00/hr`).
   - Para papers, tabelas de benchmark, figuras e pacotes de reprodutibilidade (`paper_latex/`): execute **obrigatoriamente** a verificação completa dos **3 pareceristas independentes** (`Top-Venue Reproducibility Referee`, `Hostile Scientific Referee` e `ACM TOMS / SC Senior Editor`) até **`3/3 VERDICT: CLEAN_ZERO_BUGS`**, seguindo todas as regras de [scientific_publishing_gate.md](./references/scientific_publishing_gate.md).
