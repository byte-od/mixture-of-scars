# Roadmap Soberano `native/` (`MoS` + `SCache` $\mathcal{O}(1)$)

> **Diretriz Inviolável ([AGENTS.md](../AGENTS.md)):**
> Toda evolução ocorre 100% em `native/` (`C99/C11 SIMD`, `Apple Metal/MSL Zero-Copy`, `NVIDIA CUDA 80GB C++20/PTX/WMMA`), com zero Python/PyTorch/NumPy/autograd, zero Gaussianas desde $T = 0$, zero-sync nos hot paths GPU e `SCache` estritamente $\mathcal{O}(1)$ em memória ($\Delta\text{bytes} = 0$).

---

## 1. Status Concluído
- **Estabilização & Revisão Adversarial em Pares (`CLEAN_ZERO_BUGS`):** correções de `§3.1/#6` (`r_s % 4 != 0`), `Flaws A–H`, `GPU-1..GPU-6`, `V4-01..V4-08`, blindagem Lei 1 de containers `mmap` + `scar_spans64_verify_disjoint` + `CRC32`, *tombstones* GDPR multi-espelho em `.uscar v2` e higiene `SCAR_TEST_TMPDIR`.
- **Notebook Colab 80GB (`Scar Lean L1..L8`):** [Scar_Lean_Train_Colab_80GB.ipynb](./colab/Scar_Lean_Train_Colab_80GB.ipynb) com presets calibrados (`quick_smoke`, `medium_512mb`, `heavy_80gb`, `custom`), estimador *pre-flight* de VRAM e download automático de corpus UTF-8 para `.scarshard`.

---

## 2. Marcos Pendentes (`M1–M7` em `native/`)

| Marco | Escopo Principal |
| :--- | :--- |
| **M1** | Núcleo C11/SIMD unificado (`scar_parallel_chunks`, `scar_arena_t`, `VQ4`, `E8` decode/gather vetorizados NEON/AVX2, `< 0.5 µs`/bloco). |
| **M2** | Encoders 2D nativos (`VQ4`/`E8`, `ASVD INT4` via `scar_jacobi_svd_tall_f64`, infill em `double`, preservação bitwise `-0.0f`) e `SCache` físico unbounded. |
| **M3** | Blindagem numérica `SCache` físico ($2^E$ incondicional + EWMA bidirecional) e `P_biorth` / `OSP` robusto bifurcado. |
| **M4** | `ScarCodecND` + `SCARNDv1` `mmap` & extensão `SZR6` Zarr v3 N-D (`1..32`, 14 dtypes, `ScarStrideView` in-place, zero `malloc`). |
| **M5** | Paridade & aceleração GPU nativa (`Metal` + `CUDA`) compartilhando contratos C11 (`D4 VQ4`, `ScarCodecE8`, `ScarCodecND`, `SCache` físico, `P_biorth`/`OSP`, `SZR6` 14 dtypes) + **Pesquisa $\mathcal{O}(1)$ estilo `SCache` para `Chunkwise WY`** *(detalhada na Seção 3)*. |
| **M6** | Laboratório de física 100% nativo (`libscar_physics_io`, parsers FITS/NetCDF3/EDF/WFDB212/GeoCSV + `PhysicalScarLab`) e sinergia `Gate G0` / Cayley pré-`E8`. |
| **M7** | Auditoria final de pureza (`otool -L` / `ldd` sem libs externas, varredura estática `AGENTS.md`, `SCache delta_bytes == 0` em $T = 50.000$ e $200.000$) e arquivamento definitivo de código legado fora de `native/`. |

---

## 3. Frente Dedicada (Marco M5): Soluções $\mathcal{O}(1)$ estilo `SCache` para o `Chunkwise WY`

- **Gargalo identificado:** `cuda_wy_fwd_scan` e `cuda_wy_bwd_scan` ([scache_uscar_rrr.cu](./src/cuda/scache_uscar_rrr.cu)) já mantêm o estado persistente `ScarBusStateO1` estritamente $\mathcal{O}(1)$ em memória ($\Delta\text{bytes} = 0$ em $T$), porém executam $T / C$ recorrências sequenciais de chunks por passo (`wy_chunk_size = 16` → `128` passos sequenciais em `T = 2048`), tornando a profundidade temporal proporcional a $T$ em horizontes longos (`T >= 2048`).
- **Direções de pesquisa/engenharia soberana a explorar** *(100% Pós-Backprop `@no_grad`, 100% Zero-Sync, Zero-Gaussiana, `SCache delta_bytes == 0`)*:
  1. **Prefix-Scan Paralelo Associativo ($\mathcal{O}(\log(T/C))$):** compor operadores afins/ortogonais de transição entre chunks `WY` $(A_c, B_c)$ diretamente na GPU por árvore binária paralela sem aumentar o footprint persistente nem alocar fita $\mathcal{O}(T)$.
  2. **Agregação de Profundidade Constante estilo `SCache` guiada por surpresa:** saltar chunks de baixa surpresa (`beta -> 0`) via `Gate G0` / compactação `F2` e substituir varreduras sequenciais longas por `WY` local em janela fixa acoplada a consultas $\mathcal{O}(1)$ no `BiorthogonalDualWheel` e cartuchos `.uscar v2`, desacoplando o tempo de parede por passo de $T$.
  3. **Preservação Exata do Adjunto Analítico Reversível $\mathcal{O}(1)$:** assegurar derivadas analíticas exatas (validadas por diferenças finitas centrais em [test_titan_cuda.cu](./tests/test_titan_cuda.cu)) em ambas as variantes, sem reintroduzir autograd ou fita de ativações $\mathcal{O}(L \cdot T)$.
- **Critérios objetivos de aceitação:**
  - `SCache delta_bytes == 0` invariante para $T \to \infty$ (sem teto artificial de `34.8 KB`).
  - Erro relativo por diferenças finitas centrais `rel_l2 < 2e-3` no pullback de `SCache` (`Gate 3` de `test_titan_cuda`).
  - Zero sincronismos bloqueantes host-device nos hot paths ativos e ganho mensurável de `ms/step` em `T = 2048..16384` em `NVIDIA CUDA 80GB`.
