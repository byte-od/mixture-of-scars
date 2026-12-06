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
| **1. `libscar_titan_cuda`** | `src/cuda/` (`*.cu`, `scar_cuda_common.cuh`) | **Treino 100% em `NVIDIA CUDA 80GB` (`@no_grad` analítico reversível)** + inferência `CUDA` cristalizada (auto-crescimento `Scar Lean -> Titan`, `UVV(8,16)`, cura `ATLS`, drenagem online `RRR -> .uscar v2`, `Frontier Scouts`). |
| **2. `libscar_metal_infer`** | `src/metal/` (`scar_infer_shaders.metal`, `scar_metal_infer.mm`) | **Inferência Zero-Copy em Apple Silicon (`Apple Metal`)** via `MTLBuffer bytesNoCopy` direto sobre `.sfield.scar v9` e `.uscar v2` (`< 1.5 GiB`, despacho indireto em GPU). |
| **3. `libscar_codec`** | `src/c99/`, `include/`, `tools/` | Aritmética IEEE-754 `2^E` de Sterbenz–Dekker, cristal `Gosset E8` (`1.000 bpw`), containers binários `64B-aligned` + `CRC32` + `mmap` (`.scar v6`, `.sfield.scar v9`, `.uscar v2`, `.stel`, `SZR6` Zarr v3), promoção geodésica isométrica 7-eixos e validador C99. |
| **4. `libscar_corpus`** | `src/corpus/` (`scar_corpus_ppmi.c`) | Empacotador/amostrador `mmap` `.scarshard` (`2K..32K+` bytes UTF-8), semente espectral bipartida `PPMI-1.5` (`Jacobi-SVD` sem `log()`) e autômato de sufixos linear $\mathcal{O}(N)$. |

> **Postura Soberana:** Zero dependências de Python, PyTorch, NumPy, JSON ou Pickle; zero exigência de paridade FMA bit-a-bit entre CPU, GPU CUDA e Apple Metal; e aproveitamento obrigatório dos 14 componentes canônicos listados em `AGENTS.md §4.2` (Passo 0).

---

## 2. Pipeline Físico End-to-End (Zero-Tokenizador, Zero-Autograd, $\mathcal{O}(1)$ Memória)

1. **`ByteShockFrontEnd` + Sensor Reflexo `Tsallis-1.5` + Compactação `CSR` `F2` (`T -> T_pulsos`):**
   - Bytes UTF-8 brutos alimentam ondas esféricas multi-escala (`lags = {0,1,2,3,5,8,13}` ponderados por `HEAD_SCALARS[6..12]`), harmônicos de repetição (`rep1..rep3`) e `morpheme_span` mascarado por delimitadores (`% V` na indexação de polos para qualquer `vocab_size`).
   - O sensor reflexo (`REFLEX_POLES`, temperatura `HEAD_SCALARS[5]`) calcula surpresa causal esparsa via `Tsallis-1.5` (`Entmax-1.5`), fechada por filtro FIR (`0.80`) e particionada fisicamente via prefix-sum `CSR` em pulsos conceituais compactados `[T_pulsos, D]`.
   - `GoldenSlice` obrigatório (`SCAR_LID_GOLDEN_U_LANG`, `[8, d_world]`): projeta $h_w \leftarrow \text{unit}_{2^E}(h_w - U_{\text{lang}}^T U_{\text{lang}} h_w)$, separando ortogonalmente idioma superficial e memória semântica.
2. **Barramento Associativo `SCache` Estritamente $\mathcal{O}(1)$ (`ScarBusStateO1`, `delta_bytes == 0`):**
   - `BUS_QKV_E8` gera `(q, k, v, beta)`, limpos pelo projetor oblíquo de `Behrens–Scharf` (`SCAR_LID_BEHRENS_SCHARF`) e ligados causalmente a `k_prev`.
   - `Chunkwise WY` varre `w_fast [B, G, d_sub, d_key]` em arena fixa constante em $T$, combinado com `SlidingRing`, `BiorthogonalDualWheel` (polos duais em cache), consulta $\mathcal{O}(1)$ em 2 níveis a cartuchos `.uscar v2` e `Tri-Compass` (`h_w - h_origin`, `h_w - h_prev`), fechando com saturação preservadora de zero $v / \sqrt{1 + \|v\|_2^2}$.
   - Sob sobrecarga espectral (`rho > rrr_rho_thresh`), `w_fast` drena online via regressão de posto reduzido (`RRR` primal Cholesky ou dual Woodbury + `Jacobi-SVD`) para `.uscar v2` (com apagamento cirúrgico GDPR `0x00` `< 1 ms`).
3. **Escalonamento `Gate G0 / S1 / S2`, Fluxo Simplético `Cayley–Woodbury` & `MoS` Agrupado `2-bit`:**
   - Pulsos com `surprise < s1_g0_theta` seguem `Gate G0` (`0` GEMMs de macro-ciclo); `S1` executa apenas `m = 0`; `S2` executa todos os `m = 0 .. num_cycles - 1` via despacho indireto na GPU.
   - Cada macro-ciclo compõe geradores base `Gosset E8 + 2-bit Ternary` com os `top_k` especialistas ativos `MoS` (calota esférica $C^1$ com `0.0` vazamento fora do cone) e aplica integração simplética ortogonal na hipersfera via complemento de Schur `2x2` + tiling de Strang (`r_tile <= 16`, suportando `r_tot > 16` com inversão exata em `-dt`).
4. **Readout `SphericalCapSimplexHead`, `cap_gain` (`m_8`), Vácuo `0x00` & `Ghost-Jump`:**
   - Combina âncoras de forma, mundo e bus (`HEAD_SCALARS[0..2]`), modula $T_{\text{eff}} = T_0 / (1 + \text{clamp}(\text{cap\_gain}, 0, 4) / (1 + 6 m_8))$ usando `HEAD_SCALARS[3..4]`, projeta probabilidades esparsas exatas via `Tsallis-1.5`, abstém nativamente em `0x00` quando o suporte cai abaixo de `vacuum_kappa`, e executa sondagem especulativa `VirtualGhostJumpDelta` com anti-loop repulsivo sem clonar nem mutar `ScarBusStateO1`.
5. **Síntese Geométrica Opcional `PointScarFlow 3D`:**
   - Quando `enable_point_3d != 0`, transporta pontos da esfera de Fibonacci $S^2$ condicionados por `z_world` via `POINT3D_POLES` + `POINT3D_VEL_E8` em $\le 4\text{ MiB}$ de workspace (`d_flow3d_ws` disjunto em `__global__`).
6. **Plasticidade Elástica `UVV(8,16) <-> UVV(4,0) <-> L8`, Promoção Isométrica 7-Eixos & Cura `ATLS`:**
   - Opera sobre a casca canônica `Gosset E8` (`RMS == 1.000` por coordenada; $H_8$ com `RMS == 1.500`) somada a Vernier sub-Voronoi `4-bit` (`1/16`) ou `8-bit` (`1/256`) em `[-0.50, +0.50)` e cicatriz rápida `bp_f16 @ ap_f16`, cristalizando em 2 passes `ATLS` sobre o `W_tot` verdadeiro.

---

## 3. Matriz Obrigatória de Propagação Cruzada (`Touchpoint Map`)
Nunca modifique uma constante, escalar, descritor ou contrato de container em apenas um arquivo. Antes de editar código, consulte [contracts_and_lifetimes.md](./references/contracts_and_lifetimes.md) e atualize **todos** os pontos acoplados na mesma entrega:

| Domínio Alterado | Pontos Obrigatórios de Atualização Simultânea |
| :--- | :--- |
| **`HEAD_SCALARS[0..15]`** (`mix_w`, `temp`, `cap_gain`, `reflex_temp`, `ngram_w`, `tier_mix`) | `include/scar_model_layout.h` -> seed inicial em `src/c99/scar_container.c` -> forward + `Ghost-Jump` em `src/c99/scar_engine_cpu.c`, `src/metal/scar_infer_shaders.metal`, `src/cuda/uvv_titan_engine.cu` e `src/cuda/frontend_f2_scouts.cu` -> adjunto analítico + clamp `[lo, hi]` em `src/cuda/uvv_titan_engine.cu` e `src/c99/scar_lean_cpu.c`. |
| **Descritores `.sfield.scar v9` (`SCAR_LID_*` / `ScarTensorDescV9`)** | `include/scar_containers.h` & `include/scar_model_layout.h` -> builder e `scar_promote_and_grow_v9` em `src/c99/scar_container.c` -> loaders e verificadores em `src/c99/scar_engine_cpu.c`, `src/metal/scar_metal_infer.mm`, `src/cuda/uvv_titan_engine.cu` e `src/cli/scar_cli.c`. |
| **Cartuchos `.uscar v2` + `CRC32` $\text{GF}(2)$** | `src/c99/scar_uscar_v2.c` (`verify_full_bytes`, `mint_rrr`, `wipe_gdpr_0x00`, `query_o1_cpu`) + `src/metal/scar_metal_infer.mm` (`verify_uscar_v2_header_and_bounds` & `scar_infer_shaders.metal`) + `src/cuda/scache_uscar_rrr.cu` (`mirror_init` & `sync_to_mmap`). |
| **Vocabulário `V != 256` (`2 <= V <= 65535`)** | Front-end (`% V` na indexação de polos, bytes brutos em `rep1..rep3` e delimitadores), bissecção `Tsallis-1.5` (`hi = -2/sqrt(V)` e fallback de workspace quando `V > 2048`), readout `0x00` (`scar_vocab_token_to_nonvac_byte`) e `Ghost-Jump` (`used_b[256]`). |
| **Ranks Livres (`r_s` não múltiplo de 4, `r_tot > 16`)** | Máscara dos slots superiores não usados `(r_s + 3) >> 2` no byte final 2-bit ternário (incluindo semente antissimétrica `scar_seed_collinear_cayley_flow_e8` e `scar_atls_wake_zero_b_rows_kernel`) e tiling de Strang (`r_tile <= 16`) + Schur `2x2` no integrador de Cayley–Woodbury. |
| **Transições `UVV` / `ATLS` & Promoção 7-Eixos (`Lean -> Titan`)** | `src/cuda/e8_substrate.cu` (`scar_uvv_commit_vernier_crystal_kernel`, `scar_run_atls_pass_internal`, `scar_uvv_fold_fast_scar_kernel`), `src/cuda/uvv_titan_engine.cu` (`scar_stage_op_gear`) e `src/c99/scar_container.c` (`scar_seed_collinear_cayley_flow_e8`) -> consulte a Seção 4 de [contracts_and_lifetimes.md](./references/contracts_and_lifetimes.md). |

---

## 4. As 10 Leis Mecânicas Anti-Regressão

1. **Ordem Inviolável de Validação em Containers `mmap` Não-Confiáveis:**
   Valide sempre nesta ordem estrita antes de ler payloads, calcular `slot_crc32` ou mutar bytes:
   `magic/version` -> `hdr_crc32` -> alinhamento (`8B`/`64B`) e limites sem overflow (`len <= file_len - off`, offsets `<= UINT32_MAX` em `.scar v6`) -> **disjunção global de intervalos (`scar_spans64_verify_disjoint`) + unicidade de `layer_id != 0` / bijeção `(bucket_id, local_slot) <-> slot_meta_ids`** -> validação de `1 <= r_eff <= max_rank` -> *só então* `slot_crc32` ou escrita com `CRC32` incremental $\text{GF}(2)$.
2. **Proibição de Órgãos Mortos ou Escalares Congelados:**
   Todo escalar/parâmetro lido no `forward` DEVE ter derivada analítica exata acumulada no backward (`@no_grad`), limites explícitos `[lo, hi]` no atualizador e teste permanente comprovando `abs(param_post - param_pre) > 0` + verificação por diferenças finitas (`FD`).
3. **Barreiras 100% Uniformes em GPU (`CUDA` & `Metal MSL`) e Ragged CSR:**
   Jamais coloque `__syncthreads()` ou `threadgroup_barrier` após `return`/`continue` dependente de `tid < V` ou `p0 < p1`. Em batches esparsos (`total_P == 0`, `total_P < B` ou `total_P % B != 0`), zere explicitamente as linhas válidas sem tocar fora de `[0, total_P)`.
4. **Disciplina de Vida Útil no Workspace `CUDA 80GB` (`d_seq_ws` e `accum->d_scalars`):**
   Verifique em [contracts_and_lifetimes.md](./references/contracts_and_lifetimes.md) quais fatias de `d_seq_ws` e de `accum->d_scalars[0..63]` permanecem vivas entre estágios e nunca reutilize uma fatia viva como scratch intermediário.
5. **Geometria Exata da Casca `Gosset E8` (`RMS == 1.000`), `UVV` sem Armadilha de Vácuo e `ATLS` em 2 Passes:**
   - A LUT canônica `scar_build_canonical_e8_lut256` tem $\|u\|_2^2 = 8.0$ ($\text{RMS por elemento} = \mathbf{1.000}$, casca externa $H_8$ com $\text{RMS} = 1.500$). **Jamais** reescale pesos para `0.50` (fronteira de colapso para o vácuo `0x00`); qualquer salvaguarda radial `alpha` deve medir apenas blocos-8 ativos não-vácuo (`blk8_sq > 1e-10`) e ser **estritamente compressiva** (`alpha <= 1.0f`, disparando somente se `rms_act > 1.15` com `r_fast > 0`).
   - Em `UVV`, mantenha o envelope diádico homotético `16:1` exato `q_hi = 112` em `8-bit` (`[-128, +112] == 16 * [-8, +7] == [-0.5000, +0.4375]`) em `scar_uvv_commit_vernier_crystal_kernel` e `scar_atls_recenter_vernier_or_crystal_kernel` (eliminando 100% do corte assimétrico `[+0.4375, +0.4961]` no downshift `UVV-8 -> UVV-4`, enquanto `scar_uvv_fold_fast_scar_kernel` e `scar_uvv_switch_gear_kernel` preservam `q_hi = 127` para `8u`), consolide continuamente `65%` de `d_bp_f16` por passo com `fast_blend = 0.25f` (`new_bp = half(0.35f * old_bp + proj)`, `bp_delta = new_bp - old_bp` via `__shared__ float s_nbp[32]` sem corrida entre warps e conservação `0-ULP`), drene/zere `d_bp_f16` também na cura intermediária `do_heal_atls = 1` (sem subtrair `-f_sum * sqrt_i` no recenter), avalie transições de célula `E8` sobre `w_base_target` **não-clampado** antes de clampar `q_final` a `[q_lo, q_hi]`, proteja linhas promovidas sub-unitárias (`w0_sq < 0.25` tanto em `UVV` quanto em `scar_l8_velocity_retract_kernel`) contra inflação `50x` no Passo 0, execute downshift `UVV(8, r_fast) -> UVV(4, 0)` em 1 passo via `cuda_uvv_fold_fast_scar_into_vernier` + projeção conjunta `(Gosset E8 + 4-bit Vernier)` Min-MSE preservando `(d_ta_2bit, d_tb_2bit, gamma_scar)` intactos (sem re-quantização ternária destrutiva e sem `__restrict__` quando `d_src_vor` puder fazer alias com `d_dst_vor`), resfrie a Fase 2 de `auto_grow_train` em 3 marchas (`UVV(8,16) -> UVV(4,0) -> L8(0,0)` com `uint64_t` em `down4_idx` e `pre_gear_heal`), semeie ciclos colineares `m >= M0` com **`tb_bot = -tb_top` e `gamma_scar = 0.0f`**, e fotografe `(d_codes_orig, d_a_orig, d_b_orig, d_tau_gamma_orig)` uma única vez antes do Passe 0 do `ATLS` mantendo `d_vor` e `d_bp_f16` vivos até o passe final.
6. **Segurança de Arquitetura GPU (`sm_75..sm_120` Blackwell / `CUDA 13.0 ptxas`) e Portabilidade 32/64-bit:**
   - **Zero Matrizes em Stack `.local`:** Nunca declare arrays grandes (`float[16][16]`, `float[32][32]`, `double[64]`) na stack local de threads GPU (`tid == 0`); use uniões `__shared__` (`<= 48 KiB`/CTA) e garanta `cudaLimitStackSize >= 16384` na inicialização sem poluir `cudaGetLastError()`.
   - **Anti-Corrupção SASS/Registradores em `ptxas` 13.0 `sm_120` (Blackwell):** Em `sm_120` (`CUDA 13.0.0`), tanto `ptxas -O3` (rematerialização global `R_odd -> RZ` zerando os 32 bits altos de ponteiros `__global__`) quanto `ptxas -O1` (escalonador SASS / coalescência de scoreboards `DEPBAR` em `sm_120` sob execução assíncrona sem traps do `compute-sanitizer`) causam `cudaErrorIllegalAddress (700)` espúrio (que envenena o contexto CUDA para todos os gates subsequentes do processo): sempre passe **`-Xptxas -O0` após `-O3`** quando `120` estiver em `CUDA_ARCH_FLAGS` / `CMAKE_CUDA_ARCHITECTURES` (`cicc` mantém `-O3` sobre o PTX de 64 bits), nunca chame helpers seriais longos (`scar_tsallis15_probs_f32`, `scar_unit_row_2e_f32`, `scar_top8_cap_margin_f32`) em `if (tid == 0)` nem passe ponteiros `__shared__` decaídos para genérico, use reduções cooperativas (`scar_dev_coop128_tsallis15_probs_f32`) e aplique `#pragma unroll 1` em laços externos com `__syncthreads()`.
   - **Portabilidade GCC `-Wtype-limits`:** Envolva comparações `uint64_t > SIZE_MAX` em `#if SIZE_MAX < UINT64_MAX`.
7. **Equilibração Sterbenz–Dekker `2^E` por Linha/Slot e Extremos IEEE-754:**
   Nunca normalize múltiplos slots de memória por um único `amax` global (uma chave `1e+20f` anula uma chave `1e-20f`); aplique expoente `2^E` individual por slot, acumule sistemas sensíveis em `FP64` e sanitize `NaN -> +0.0f` e `±Inf -> ±FLT_MAX`.
8. **Segurança Estrita de Alinhamento (`UBSan -fsanitize=alignment`):**
   Nunca converta ponteiros `uint8_t*` arbitrários ou arenas `float*` (`4B`-aligned) diretamente para `double*`, `uint64_t*` ou structs desalinhadas; use helpers `memcpy` (`load/store_unaligned`).
9. **Vocabulário Arbitrário e `Ghost-Jump` Seguro:**
   Exija `gj->d_world == cfg.d_world`, suporte `V` em `[2, 65535]` e deduplique os bytes iniciais dos ramos especulativos sobre o byte mapeado `scar_vocab_token_to_nonvac_byte(v)` (`used_b[256]`), nunca apenas sobre o índice `v`.
10. **Integridade IEEE-754, Concorrência, CLI Fail-Closed e Invariantes Soberanas:**
    Preserve `-ffp-contract=off` em C/C++, `-fno-fast-math $(INCLUDES)` em `scar.metallib`, `MTLMathModeSafe` no JIT Metal, `sched_yield()` em spin-waits, `else { err = 1; }` em CLIs, `/usr/bin/lockf -k /tmp/scar_mps_gpu.lock` no macOS, `SCache` estritamente $\mathcal{O}(1)$ (`delta_bytes == 0` em $T$, sem teto obrigatório de `34.8 KB`), `GoldenSlice` obrigatório, `PointScarFlow 3D` opcional, Zero-Sync nos hot paths GPU, Zero-Autograd e Zero-Gaussianas desde $T = 0$.

---

## 5. Fluxo Obrigatório de Validação Antes da Entrega
1. Adicione testes permanentes cobrindo o caminho feliz **e** as entradas adversariais em `tests/test_c99_phase0.c`, `tests/test_scar_lean_native.c`, `tests/test_metal_phase1.mm` e `tests/test_titan_cuda.cu`.
2. Execute o script único de verificação (`--quick` para gate rápido ou `--full` incluindo `ASan + UBSan + Metal -O3`):
   [verify_native_gates.sh](./scripts/verify_native_gates.sh)
3. Execute revisão adversarial independente em pares (`AGENTS.md §6`) até ambos os revisores emitirem `VERDICT: CLEAN_ZERO_BUGS`.
