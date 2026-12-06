# Roadmap Soberano `native/` (`MoS` + `SCache` $\mathcal{O}(1)$)

> **Diretriz Inviolável ([AGENTS.md](../AGENTS.md)):**
> Toda evolução ocorre 100% em `native/` (`C99/C11 SIMD`, `Apple Metal/MSL Zero-Copy`, `NVIDIA CUDA 80GB C++20/PTX/WMMA`), com zero Python/PyTorch/NumPy/autograd, zero Gaussianas desde $T = 0$, zero-sync nos hot paths GPU e `SCache` estritamente $\mathcal{O}(1)$ em memória ($\Delta\text{bytes} = 0$).

---

## 1. Status Concluído
- **Estabilização & Revisão Adversarial em Pares (`CLEAN_ZERO_BUGS`):** correções de `§3.1/#6` (`r_s % 4 != 0`), `Flaws A–H`, `GPU-1..GPU-6`, `V4-01..V4-08`, blindagem Lei 1 de containers `mmap` + `scar_spans64_verify_disjoint` + `CRC32`, *tombstones* GDPR multi-espelho em `.uscar v2` e higiene `SCAR_TEST_TMPDIR`.
- **Validação `100%` em `NVIDIA RTX PRO 6000 Blackwell` (`sm_120`, `96 GiB VRAM`):** `test_c99_phase0` (`8/8`), `test_scar_lean_native` (`5/5`) e `test_titan_cuda` (**`90/90` checks aprovados**, `0` warnings, `0` crashes CUDA, `Gate 7.3` `logit_cos = 0.999861` com envelope homotético `16:1`).
- **Cristal `Scar Lean D=512` em `TinyStories` + Paridade Cross-Hardware (`Blackwell CUDA` $\to$ `Apple Metal M2 Zero-Copy`):** treino soberano `@no_grad` (`450` passos em `.scarshard` `128 MiB`, `loss 3.7639 -> 0.6019`, `SCache_dB == 0`, `VRAM = 61.21 MiB`), exportado em [artifacts/scar_lean_colab/](../artifacts/scar_lean_colab/) (`.sfield.scar v9` `7.6 MiB`, `.uscar v2` `9.5 MiB`, `.stel v1` `32 KiB`, `CRC32 = OK`) com geração UTF-8 byte a byte `160/160` idêntica entre `CUDA sm_120` e `Apple Metal M2 Zero-Copy`.
- **Notebook & Runbook Colab 80GB (`Scar Lean L1..L8`):** [Scar_Lean_Train_Colab_80GB.ipynb](./colab/Scar_Lean_Train_Colab_80GB.ipynb) e [colab_cuda_80gb_runbook.md](../.agents/skills/scar-native-engineering/references/colab_cuda_80gb_runbook.md) com presets calibrados, runner assíncrono e protocolo de desligamento imediato (`0.00/hr`).
- **Frente Dedicada M5 (`Seções 3 & 4`) — `Chunkwise WY` em SRAM Cooperativa Estritamente $\mathcal{O}(1)` + `UVV` de Cristal Aninhado `0.0-ULP` + `ATLS` Deflacionado Posto-a-Posto + Resfriamento `Cosine lr / Noble-8 QMC`:** inversão cooperativa `N = L_m^{-1}` em SRAM (`37.76–39.79 KiB < 48 KiB`), cache $\mathcal{O}(1)$ `g_u_ext` em `d_wy_ckpt` (`0` fita $\mathcal{O}(T/C)`), gating `100%` Zero-Sync de `RRR` / `.uscar v2` (`d_total_minted`, `d_any_tr`), operador `forward`/`bwd_x` no cristal aninhado (`max_abs_diff == 0.0f`, `logit_cos == 1.0000000` em todas as trocas `UVV(8,16) <-> UVV(4,0) <-> L8(0,0)` e exportação `.sfield.scar v9`), deflação `ATLS` posto-a-posto sem buffers `[O, I]` e `--cosine-lr` (`--lr-min-scale`) acoplado ao dither `Noble-8 QMC`.

---

## 2. Marcos Pendentes (`M1–M7` em `native/`)

| Marco | Escopo Principal |
| :--- | :--- |
| **M1** | Núcleo C11/SIMD unificado (`scar_parallel_chunks`, `scar_arena_t`, `VQ4`, `E8` decode/gather vetorizados NEON/AVX2, `< 0.5 µs`/bloco). |
| **M2** | Encoders 2D nativos (`VQ4`/`E8`, `ASVD INT4` via `scar_jacobi_svd_tall_f64`, infill em `double`, preservação bitwise `-0.0f`) e `SCache` físico unbounded. |
| **M3** | Blindagem numérica `SCache` físico ($2^E$ incondicional + EWMA bidirecional) e `P_biorth` / `OSP` robusto bifurcado. |
| **M4** | `ScarCodecND` + `SCARNDv1` `mmap` & extensão `SZR6` Zarr v3 N-D (`1..32`, 14 dtypes, `ScarStrideView` in-place, zero `malloc`). |
| **M5** | Paridade & aceleração GPU nativa (`Metal` + `CUDA`) compartilhando contratos C11 (`D4 VQ4`, `ScarCodecE8`, `ScarCodecND`, `SCache` físico, `P_biorth`/`OSP`, `SZR6` 14 dtypes) *(Seções 3 & 4 concluídas: `Chunkwise WY` SRAM Cooperativa $\mathcal{O}(1)$ + `UVV` Cristal Aninhado `0.0-ULP` + `ATLS` Rank-by-Rank)*. |
| **M6** | Laboratório de física 100% nativo (`libscar_physics_io`, parsers FITS/NetCDF3/EDF/WFDB212/GeoCSV + `PhysicalScarLab`) e sinergia `Gate G0` / Cayley pré-`E8`. |
| **M7** | Auditoria final de pureza (`otool -L` / `ldd` sem libs externas, varredura estática `AGENTS.md`, `SCache delta_bytes == 0` em $T = 50.000$ e $200.000$) e arquivamento definitivo de código legado fora de `native/`. |

---

## 3. Frente Dedicada (Marco M5 — Concluída): `Chunkwise WY` em SRAM Cooperativa Estritamente $\mathcal{O}(1)$ + Gating Zero-Sync `RRR` / `.uscar v2`

- **Decisão arquitetural soberana (`100%` $\mathcal{O}(1)$ persistente e transiente):**
  - **Descartados por violação algorítmica:** (a) fita Hillis–Steele de operadores afins `(A_m, B_m)` em `[max_chunks * G, dk, dk]` (cresce linearmente em $\mathcal{O}(T/C)$ na VRAM transiente), (b) substituição da regra Delta em `W_fast` por rotores ortogonais `Cayley–Woodbury` (incapazes de sobrescrever seletivamente chaves colineares sem girar subespaços ortogonais) e (c) inversão reversa Sherman–Morrison desancorada $(1 - \beta_t)^{-1}$ (instabilidade exponencial de Lyapunov em tempo reverso).
  - **Arquitetura implementada ([scache_uscar_rrr.cu](./src/cuda/scache_uscar_rrr.cu)):** mantém `ScarBusStateO1` e a arena `2-level sqrt(N_chunks)` `d_wy_ckpt` (`12` slots fixos, $\Delta\text{bytes} = 0$ em $T$), eliminando a substituição serial de 1 lane por inversão cooperativa *in-place* `N = L_m^{-1}` (`diag(N) == 1.0f`) em SRAM (`<= 39.79 KiB < 48 KiB`), aplicação paralela nos 32 lanes do warp, `s_dec_end` pré-computado `0-ULP`, cache $\mathcal{O}(1)$ `g_u_ext` em `d_wy_ckpt` para todos os canais `s >= 64` (zero recomputação $\mathcal{O}(C^2)$ em `D >= 512`) e curto-circuito `100%` Zero-Sync de `RRR` / `.uscar v2` via `d_total_minted` e `d_any_tr`.

---

## 4. Frente Dedicada (Marco M5 — Concluída): Matemática Exatamente Isométrica (`0.0-ULP`, `logit_cos == 1.0000000`) em 100% das Transições `UVV <-> L8` & `ATLS` Deflacionado

- **Arquitetura implementada ([e8_substrate.cu](./src/cuda/e8_substrate.cu), [uvv_titan_engine.cu](./src/cuda/uvv_titan_engine.cu)):**
  1. **Operador `Forward` / `bwd_x` Estritamente no Cristal Aninhado (`0.0-ULP`):** `ScarTitanCudaEngine` avalia `forward` e `bwd_x` exclusivamente sobre `(d_codes_u8, d_ta_2bit, d_tb_2bit, d_tau_gamma)` (`d_vor = nullptr, vernier_bits = 0, r_fast = 0`), enquanto `cuda_uvv_step_local_tiled` integra a fase simplética completa `(d_codes_u8, d_vor, bp_f16 @ ap_f16, d_mom_q, d_ta_2bit, d_tb_2bit, d_tau_gamma)` com atualização ternária `2-bit` em todas as marchas `{0, 4, 8}`. `scar_stage_op_gear` (`codes_arg = nullptr`) converte apenas a fase sub-Voronoi e `scar_flush_op_crystal` é não-destrutivo, garantindo **`max_abs_diff == 0.0f` e `logit_cos == 1.0000000`** em `UVV(8,16) <-> UVV(4,0) <-> L8(0,0)` e em `anneal_and_export_v9`.
  2. **Deflação Ortogonalizada Posto-a-Posto `ATLS` (`0` Buffers `[O, I]`):** `scar_run_atls_pass_internal` fatora sequencialmente $r = 0 \dots r_s - 1$ contra $R^{(-r)} = R^{(0)} - \sum_{k \neq r} \alpha_k b_k a_k^T$ em *streaming* e estima `gamma_scar` global por mínimos quadrados exatos.
  3. **Resfriamento Determinístico `Cosine lr` + `Noble-8 QMC` (`100%` Zero-Gaussiano):** `--cosine-lr` e `--lr-min-scale` (`[0.0, 1.0]`, default `0.10`) em `scar_train_main.cu` e `scar_lean_main.c` acoplam suavemente a amplitude do dither irracional de Kronecker `Noble-8 QMC` à taxa de aprendizado.
