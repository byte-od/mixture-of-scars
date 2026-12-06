---
name: scar-native-engineering
description: >-
  Playbook mecânico e anti-regressão para implementar, refatorar, otimizar ou auditar a stack
  nativa soberana em `native/` (C99/C11 SIMD, Apple Metal/MSL Zero-Copy, NVIDIA CUDA 80GB C++20/PTX/WMMA
  e containers binários mmap `.scar v6`, `.sfield.scar v9`, `.uscar v2`, `.scarshard`, `.stel`, `SZR6`).
  Use OBRIGATORIAMENTE antes de criar ou editar qualquer arquivo dentro de `native/`.
---

# Engenharia Nativa Soberana (`native/`) — Guia Operacional Anti-Regressão

## 1. Escopo e Postura Soberana (`AGENTS.md §3`)
- **Código 100% `native/`:** Todo desenvolvimento e manutenção ocorrem exclusivamente em `native/` (`include/`, `src/cuda/`, `src/metal/`, `src/c99/`, `src/corpus/`, `src/cli/`, `tools/`, `tests/`), sem dependências de Python, PyTorch, NumPy, JSON ou Pickle.
- **Treino Pesado (`@no_grad` Analítico Reversível):** 100% focado em **`NVIDIA CUDA 80GB`** (`src/cuda/`), cobrindo auto-crescimento `Scar Lean -> Titan`, `UVV(8,16)`, cura `ATLS`, drenagem online `RRR -> .uscar v2` e `Frontier Scouts`.
- **Inferência Nativa:** **`Apple Metal` Zero-Copy** (`src/metal/`, `MTLBuffer bytesNoCopy`) e **`GPU CUDA`** (`src/cuda/`) sobre cristais `.sfield.scar v9` e cartuchos `.uscar v2`.
- **Sem Exigência de Paridade FMA CPU/GPU/Metal:** A camada C99 (`src/c99/`, `src/corpus/`) provê containers `mmap` + `CRC32`, codec `Gosset E8`/`2^E`, empacotamento `.scarshard`, expansão geodésica AOT e motor de referência/validação.

---

## 2. Matriz Obrigatória de Propagação Cruzada (`Touchpoint Map`)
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

## 3. As 10 Leis Mecânicas Anti-Regressão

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
   - Em `UVV`, avalie transições de célula `E8` sobre `w_base_target` **não-clampado** antes de clampar `q_final` a `[q_lo, q_hi]` (evitando prender células `0x00` e raízes $D_8$), proteja linhas promovidas sub-unitárias (`allow_subunit = 1`, `p_sq < 0.25`, `fmax(nrm, 0.5)`) contra inflação `50x` no Passo 0, execute downshift `UVV(8, r_fast) -> UVV(4, 0)` em **1 passo conjunto** `(E8 + 4-bit Vernier)` Min-MSE (sem `__restrict__` quando `d_src_vor` puder fazer alias com `d_dst_vor`), semeie ciclos colineares `m >= M0` com **`tb_bot = -tb_top` e `gamma_scar = 0.0f`**, e fotografe `(d_codes_orig, d_a_orig, d_b_orig, d_tau_gamma_orig)` uma única vez antes do Passe 0 do `ATLS` mantendo `d_vor` e `d_bp_f16` vivos até o passe final.
6. **Segurança de Arquitetura GPU (`sm_75..sm_120` Blackwell / `CUDA 13.0 ptxas`) e Portabilidade 32/64-bit:**
   - **Zero Matrizes em Stack `.local`:** Nunca declare arrays grandes (`float[16][16]`, `float[32][32]`, `double[64]`) na stack local de threads GPU (`tid == 0`); use uniões `__shared__` (`<= 48 KiB`/CTA) e garanta `cudaLimitStackSize >= 16384` na inicialização sem poluir `cudaGetLastError()`.
   - **Anti-Truncamento Genérico SMEM (`ptxas` 13.0 `sm_120`):** Não passe ponteiros `__shared__` para helpers com laços aninhados longos (ex.: `scar_tsallis15_probs_f32`); use scratch disjunto em `__global__`, `#pragma unroll 1` nos laços externos e `__float_as_uint` / `__uint_as_float` sob `#ifdef __CUDA_ARCH__`.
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

## 4. Fluxo Obrigatório de Validação Antes da Entrega
1. Adicione testes permanentes cobrindo o caminho feliz **e** as entradas adversariais em `tests/test_c99_phase0.c`, `tests/test_scar_lean_native.c`, `tests/test_metal_phase1.mm` e `tests/test_titan_cuda.cu`.
2. Execute o script único de verificação (sem flags para gate rápido ou `--full` incluindo `ASan + UBSan + Metal -O3`):
   [verify_native_gates.sh](./scripts/verify_native_gates.sh)
3. Execute revisão adversarial independente em pares (`AGENTS.md §6`) até ambos os revisores emitirem `VERDICT: CLEAN_ZERO_BUGS`.
